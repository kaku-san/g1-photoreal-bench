# Five customers at Nukkad Kirana

[**Inside the shop**](../../../gallery/kirana-orders.mp4) · [All five G1s in one shot](../../../gallery/kirana-orders-uncut.mp4) · [The basket that tipped](../../../gallery/kirana-release.mp4) · [Run a new shift](#run-a-new-shift)

[![A Unitree G1 sets Ravi's order on the customer tray in Nukkad Kirana](../../../gallery/kirana-orders.png)](../../../gallery/kirana-orders.mp4)

Watch the basket marked **#424**. Ravi orders ghee, Assam tea, sugar, salt and lime soda. Five gates open, the packs fall into his basket, and the loading table slides it to G1-1. The robot lifts it with both hands, walks across the shop and releases it onto Ravi's counter. The tray slides toward him. A simulated receipt records ₹170.

All five robots share one continuous 16-second MuJoCo scene, with no reset between lifting, walking and release. The [store film](../../../gallery/kirana-orders.mp4) shows the original controller in Blender. The [uncut view](../../../gallery/kirana-orders-uncut.mp4) shows the revised release in MuJoCo with the same five orders, seed 42. Both completed all five. These illustrated orders are separate from the benchmark.

| Guest | Robot | Requested packs | Simulated bill |
|---|---|---|---:|
| Dev | G1-2 | Masala chips, masala tea, chana dal | ₹119 |
| Kabir | G1-3 | Bhel mix, chilli powder | ₹86 |
| Meera | G1-4 | Filter coffee, bread, instant noodles | ₹136 |
| Ravi | G1-1 | Ghee, Assam tea, sugar, salt, lime soda | ₹170 |
| Asha | G1-5 | Jeera cookies, sugar, glucose biscuits, cardamom, vermicelli | ₹147 |

[Recorded orders and times](updated/meta.json) · [Receipts](updated/receipts.json) · [Actuator commands](updated/controls.npz) · [Original recording](film)

## Why two baskets tipped

In [order 11014](initial/orders-1101.json) the basket of salt and peanuts was already resting flat on Asha's tray. The tray started moving at 12.80 s. The robot's hands brushed the basket again as it traveled out, and the basket rolled onto its side. A second two-pack order, [11074](initial/orders-1107.json), failed in the same way. Both robots stayed standing. An item-count check alone would have accepted both.

[Watch the original and revised releases side by side at half speed](../../../gallery/kirana-release.mp4). We widened the hands during withdrawal and delayed collection by at least 460 ms. The revised tray controller checks that the palms are outside the basket, the basket is upright, the order matches and the tray has supported it for at least 350 ms without robot contact.

| Release rule and scene seeds | Orders with exact item IDs on the tray | Clean finishes | Touched again after release |
|---|---:|---:|---:|
| [Original, 1100–1109](initial/trials.csv) | 50/50 | 48/50 | 50/50 |
| [Wider clearance, same starts](clearance/trials.csv) | 50/50 | 50/50 | 0/50 |
| [Wider clearance, fresh starts 1200–1209](fresh/trials.csv) | 50/50 | 50/50 | 0/50 |

The first ten scenes helped tune the release. The last ten used fresh random draws and the revised controller only. Each scene has five simultaneous orders. The revised runs carried 163 packs in the paired set and 188 in the fresh set. These results describe a controlled checkout lane in simulation. They cannot establish reliability in a real shop.

**Scoring.** The [monitor](../../../worlds/kirana/service.py) tracks the centers of individual product bodies inside each moving basket. It checks for an exact match, continued containment after lift at 50 Hz, a two-pad lift over 4.5 cm, over 2 m forward with the load, at least two steps per foot while holding it, an upright robot and final basket, and no detected cross-lane or unintended floor contact. The basket must rest on the correct tray without robot contact for the final half second. The tray must travel over 45 cm with the basket still on it. Repeat contact after the first 100 ms of support is reported separately. It can occur before a successful final release. Only orders passing the full end check receive a simulated charge. Failed orders go to manual review.

## What the robots do

- **Orders and dispatch.** The [catalog](../../../worlds/kirana/engine.js) has 500 product variants. Each launch samples five baskets of two to five products, guest assignments, slot positions, arrival times, package masses, target distances and walking speed limits. The [dispatcher](../../../worlds/kirana/counter.py) matches all five orders to available stock before the shift. It uses advance knowledge of this batch. Each lane is stocked to make at least one assignment possible. Unrequested packs stay behind on the gates.
- **Physical packing.** The store's motorized split gates dispense packs into an open basket. A powered platform presents the basket to the robot. Products, gates, basket, platform, palms, feet, floor and receiving tray participate in physics. Packs are standard rigid proxies of 52–106 g. Names, sizes and prices are simulated. The system does no shelf picking or visual product recognition.
- **Walking with a load.** The pretrained [Lucky Robots G1 walker](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9) supplies the leg motion at 50 Hz. A scripted controller uses known positions to steer down each straight lane. The waist holds neutral. Arm observations going to the walker are set to the resting reference. A separate inverse-kinematics routine moves the arms and enlarged rubber palm pads. MuJoCo steps at 400 Hz. No basket is welded to a hand. No training, Astra, VLA or remote inference is used.
- **Guest collection.** The endpoint is a powered tray at the assigned guest's counter. The customer characters, gestures and wall displays are illustrative. The simulation does not model human finger contact, a shopper taking a basket away or payment processing. The shop layout and five straight lanes stay fixed. Each run covers one batch without restocking or a return trip.

## Run a new shift

On the configured Mac, open [Kirana.command](../../../Kirana.command) from the checkout. The viewer starts a new randomly seeded simulation and prints its receipts. Use **1–5** to follow one G1, **0** for the overview and **Space** to pause. The viewer has simpler graphics than the offline Blender film.

On a new checkout use Node.js, uv and the repository's Python environment. Run these commands from the root.

```sh
./setup.sh
uv pip install --target .cache/walk-runtime --no-deps onnxruntime==1.32.0
export PYTHONPATH=.cache/walk-runtime
.venv/bin/python -m worlds.kirana.service
# On macOS
./Kirana.command --seed 42
# On Linux with a display
.venv/bin/python -m worlds.kirana.service --live --seed 42
```

Omit the seed for new orders. Add `--baseline` to use the original release. The default output is under `runs/kirana`. Use `--out PATH` for a specific recording or `--short` to omit dense render frames. Reusing a seed and controller reuses the default output directory.

### Verify or repeat the experiments

The two compact recordings can be verified after setup without running ONNX. Verification reintegrates the initial state and saved controls, compares final positions and recomputes order scores. Generation uses the pinned upstream weights checked by [fetch_walk.py](../../../worlds/kirana/fetch_walk.py).

```sh
.venv/bin/python -m worlds.kirana.service --replay results/kirana/service/film --out runs/kirana/service42
.venv/bin/python -m worlds.kirana.service --replay results/kirana/service/updated
.venv/bin/python -m unittest worlds.kirana.test_service
# Regenerate the three result directories with ONNX Runtime available.
export PYTHONPATH=.cache/walk-runtime
.venv/bin/python -m worlds.kirana.service_trials --baseline
.venv/bin/python -m worlds.kirana.service_trials
.venv/bin/python -m worlds.kirana.service_trials --fresh
```

### Rebuild the videos

Use FFmpeg and local graphics access for the uncut replay and the paired handoff. For Blender, follow the [kirana studio setup](../g1) to prepare the G1 meshes, Poly Haven maps and store signs. Use an empty frame directory for each render.

```sh
.venv/bin/python -m worlds.kirana.service_video results/kirana/service/updated gallery/kirana-orders-uncut.mp4
.venv/bin/python -m worlds.kirana.service --seed 1101 --baseline --out runs/kirana/first
.venv/bin/python -m worlds.kirana.service --seed 1101 --out runs/kirana/second
.venv/bin/python -m worlds.kirana.handoff runs/kirana/first runs/kirana/second gallery/kirana-release.mp4
blender -b --factory-startup -t 6 --python-exit-code 1 -P studio/render.py -- --run runs/kirana/service42 --out frames/kirana/orders-42 --cams main --width 896 --samples 2 --start 0 --stride 2 --end 639
.venv/bin/python -m worlds.kirana.service_video results/kirana/service/film gallery/kirana-orders.mp4 --shop frames/kirana/orders-42/main
```

Model and asset credits go to [Unitree](https://www.unitree.com/opensource), [Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge), [MuJoCo](https://github.com/google-deepmind/mujoco), [ONNX Runtime](https://onnxruntime.ai/), [Poly Haven](../../pbr-manifest.json), Blender, Pillow and FFmpeg. The [original shop artwork](../../../worlds/kirana/paint.py), [guests](../../../worlds/kirana/stage_service.py), mechanism and controller integration are part of this project.
