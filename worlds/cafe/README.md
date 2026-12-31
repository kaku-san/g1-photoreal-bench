# Café v2

The right Dex3 lifts a glass from a moving counter and sets it on a tray. The left Dex3 pinches the tray handle, slides the tray toward the service zone and steadies it during release. The two wrists share a damped least-squares IK solve over both arms and the waist. The pelvis stays fixed for this world. Gravity acts on every moving link. Position servos supply feedforward gravity torques computed from an isolated robot model.

The glass, tray, canisters and 28 spherical bean proxies have independent free joints. A 16-segment shell has an open top. A visible magenta rim helps the RGB-D tracker. These trials measure retention of discrete particles and use a calibrated marker. They do not evaluate liquid dynamics or markerless perception.

## Run and inspect a trial

Run from the repository root after installing dependencies and the G1 assets. Use a fresh output folder for each run.

```sh
.venv/bin/python -c 'from worlds.cafe.physics import run; print(run("runs/cafe-demo", seed=0, mode="oracle"))'
.venv/bin/python -m core.audit runs/cafe-demo
CAFE_EVIDENCE=runs/cafe-demo .venv/bin/python -m unittest -v worlds.cafe.test_audit
```

The evidence tests take a successful trial and modify copies in memory. They remove one step of support, move one bean over the rim for one step, introduce a canister collision erase left-hand contact and introduce vertical support. The tests skip the recording-dependent checks if no evidence path is available.

For paired trials, repeat with the same seed and a separate output folder per mode. Seeds 0–9 are development smoke tests. Seeds 100–199 form the held-out suite. Camera rendering needs a working MuJoCo GL context.

| Mode | Observation and behavior |
| --- | --- |
| `oracle` | Uses the simulated world-space rim center to align the grasp. |
| `vision` | Uses the calibrated camera estimate. The policy receives rim estimates, robot joint positions and wrist force. Its private MuJoCo model contains only the robot. |
| `heuristic` | Uses the oracle rim, wrist effort and changes in rim height relative to the commanded wrist. Increases finger squeeze on slip or high effort and approaches and exits vertically for canister clearance. This is a hand-tuned baseline. |
| `astra_vision` | Uses the camera observer with a live supervisor for bounded carry duration and seating depth corrections. A requested mode alone does not establish that a model replied. Check its decision log. |

The ordinary controller tracks rim x and y until 1.49 s, then executes the transfer to a known destination. If estimates are missing it holds the last filtered position, initially the nominal start. The controller assumes a known worktop height. A successful camera trial does not establish reliable recognition of arbitrary glassware.

## Stress distribution

Each NumPy seed fixes start jitter of ±75 mm in x and ±65 mm in y, outer radius of 32–36 mm, height of 82–91 mm, mass of 120–420 g and sliding friction of 0.35–1.30. The glass accounts for 60% of the total mass and the beans share the rest. Glass geoms have priority over the dry hand friction during contact. No hidden parameter goes to the policy.

An 8 kg counter rides a slide joint driven by a force-limited velocity servo. It accelerates, reverses at 0.43–0.64 s and brakes at 0.89–1.16 s. Two or three loose canisters share the counter. During carry, the glass receives a 20 ms x-axis impulse of ±6–23 mN·s. The tray has a nominal 56 mm slide to reach the service zone.

## Independent verdict

Each 5.6 s run produces 3,360 dynamics steps. The recorder stores the cup and tray poses, bean centers, applied wrenches on watched bodies and contacts involving those bodies at 600 Hz. The full robot and scene poses, controls and sensors are sampled at 60 Hz. The offline audit ignores controller phases and uses summed normal loads above 1 mN to establish contact. It rejects missing high-rate bean evidence and any external wrench on a watched body that differs from the declared carry impulse.

- The glass must rise more than 25 mm with thumb and opposing finger loads for at least 0.5 s in aggregate. From first lift onward, every step must have support from the hand, counter or tray.
- A bean counts as spilled if its center leaves the glass's outer cylindrical envelope at any step. The audit rejects any spill, tilt of at least 45°, base below 765 mm or loaded collision of a canister with the robot, tray, glass or beans.
- The tray must travel more than 30 mm. The left hand must oppose on its handle during lift for at least 0.5 s in aggregate, remain loaded through handoff and touch it for more than 95% of the last 0.5 s.
- The glass must load the tray while both hands are engaged. Release requires 50 ms of continuous tray load with no right-hand contact. Later right-hand contact fails. This interval distinguishes chatter while opening the fingers from a regrasp. The audit applies no grace period to unsupported steps.
- Throughout the last 0.5 s the glass must stay loaded on the tray and free of the right hand, under 10° tilt, within 45 mm per horizontal axis of the target in tray coordinates and within 4 mm of the tray surface. Its position range must stay below 6 mm per axis. The tray must be upright and within 35 mm of the service zone.

`results.json` and `audit.csv` contain the verdict and trajectory hash. Use `meta.json` for the exact draw and source hashes. Keep development runs separate from held-out results.

## Development results

On the ten paired development seeds, the oracle passed 8/10 and the local heuristic passed 7/10. The oracle hit canisters on seeds 2 and 7. The vertical approach and exit avoided all canister contacts, but the heuristic had two unsupported steps each on seeds 3 and 5 and three on seed 7. On seeds 3 and 5 the gaps occurred around 4.57 s during withdrawal. The glass settled successfully in all three cases. These trials still fail the zero-gap rule. Neither baseline spilled beans. The heuristic was developed after inspecting seed 2, so these rates describe development behavior only.
