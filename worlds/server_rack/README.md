# Server rack insertion

The task starts with a loose power plug 55 mm in front of a chest-height PSU socket. Two right Dex3 fingers push its molded flange along a split service shelf. A power cable hangs through the gap. The robot releases the flange, withdraws, and a test fixture pulls the plug back. The benchmark measures mechanical seating and retention in simulation. It does not model electrical continuity, exact IEC certification dimensions or a real connector's rated pull force.

## Run and verify

Run these commands from the repository root with fresh output directories.

```sh
.venv/bin/python -m worlds.server_rack.physics runs/rack-example --mode bimanual --seed 0
.venv/bin/python -m core.audit runs/rack-example
.venv/bin/python -m worlds.server_rack.check runs/rack-example
.venv/bin/python -m worlds.server_rack.physics runs/rack-negative --mode heuristic --no-springs
```

The third command checks eight rejection paths on in-memory copies, leaving the recorded evidence untouched. The fourth runs a physical negative control with both latch springs disabled. The time series, metadata, hashes and verdict remain in each run folder.

## Physical setup

- G1 has a fixed lower body and an actuated waist, arms and hands. Gravity is enabled. Actuator commands include robot joint bias compensation. The controller initializes only robot joints before stepping and performs inverse kinematics in a separate buffer.
- The 127 g plug has six free degrees of freedom. Its front face defines the depth measurement. Four rounded runners contact the shelf, with 10 µm of initial contact compression. The shelf supports the connector through the pull test. It has no side guides.
- The socket has a 2 mm entry chamfer, a 23.8 × 17.8 mm throat around a 22 × 16 mm plug envelope and a 20 mm backstop. Each spring plunger rides over the plug shoulder and drops against the narrower neck. The wall and plunger are excluded from colliding with *each other* to allow the plunger to slide through its housing. Both collide with the plug.
- A right-angle strain relief carries an 18-link cable. Each 24 mm capsule has a damped elastic ball joint, with the remote end hanging free. The 432 mm cable weighs 61 g at seed 0. Other seeds sample 38–93 g and jitter the socket by up to 2 mm sideways and 0.65 mm vertically. Cable weight changes the load on the plug. No force assists insertion.

## Controllers

The 120 Hz controller uses a 600 Hz physics simulation. Wrist force and torque limit the press, and the index/middle fingertip force difference adjusts yaw. Position commands use the nominal workcell and plug start.

| Mode | Additional inputs or behavior |
| --- | --- |
| `heuristic` | Tactile and proprioceptive feedback with no true port or plug pose. |
| `oracle` | Also tracks the true sideways port offset. |
| `bimanual` | The left index finger advances the slack and backs off in response to touch. It clears the cable before seating. |
| `astra_vision` | The shared live observer can adjust the nominal 8 N push threshold by up to ±2 N from images and sensors. This requires a configured supervisor. |

## Audit contract

Each 4 s trial includes approach, alignment, seating and hand withdrawal. At 3.3 s the test applies a constant 2 N force in the negative X direction at the plug's center of mass for 300 physics steps. The audit uses the recorded loads and contacts independently of the phase labels.

- The plug must start at least 40 mm outside the port. Robot contact must supply at least 0.5 N, and shelf or socket contact with positive normal force must support it at every physics step.
- Depth must stay at least 14 mm with at most 4° of rotation and 1.8 mm of transverse error per axis from 50 ms before the pull through the final settling period. The plug may never pass 20.5 mm. Both hands must clear all watched bodies during retention.
- Peak force is the larger of the hand and socket interface loads, each computed by summing individual contact-force magnitudes every step. The limit is 35 N. The mean axial component of the detent normal reaction must reach at least 0.5 N during the pull, providing independent evidence of engagement.
- Any contact with a PCB, blade, adjacent harness or rack rail is a failure. The only allowed external wrench on watched bodies is the pull itself.
- Bimanual trials also require at least 30 physics steps of simultaneous left-hand contact on the cable and right-hand contact on the plug above 1 mN. The guide load may never exceed 5 N. Contact duration measures engagement and does not by itself show a reduction in cable drag.

## Local evaluation

A paired evaluation held back seeds 100–109 for the heuristic and oracle controllers. The optional guide was subsequently evaluated on those same seeds. The extrema below cover all ten trials per row. These simulated results cover only the specified perturbations.

| Controller | Passed | Minimum retained depth | Maximum retention angle | Maximum force |
| --- | ---: | ---: | ---: | ---: |
| Heuristic | 10/10 | 14.78 mm | 0.75° | 15.51 N |
| Oracle | 10/10 | 14.79 mm | 0.74° | 10.91 N |
| Bimanual | 10/10 | 15.43 mm | 0.73° | 10.91 N |

The left hand guided the cable during 80–92 simultaneous contact steps in the bimanual sweep. With the detent springs removed at seed 0, the plug pulled free, reaching 53.38 mm outside the port and striking the withdrawn hand. The audit rejected that run and all three early prototypes with intermittent loss of support.

The local run archive is under `runs/worldbench/server_rack/`. Its `rack_audit.csv` lists 46 trials including development and negative controls. The paired sweeps are under `held/`, with the optional guide runs under `bimanual/`. Each `trajectories.npz` is independently scorable with `core.audit`.
