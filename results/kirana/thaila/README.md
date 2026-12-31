# A thaila for Ravi

[**Inside Nukkad Kirana**](../../../gallery/kirana-thaila.mp4) · [The same order with and without the hand sweep](../../../gallery/kirana-thaila-compare.mp4) · [All five counters, uncut](../../../gallery/kirana-thaila-uncut.mp4) · [Try a new shift](#try-a-new-shift)

[![A G1 pushes Ravi’s tea from a tray over the rim of his thaila](../../../gallery/kirana-thaila.png)](../../../gallery/kirana-thaila.mp4)

Watch the blue Assam tea packet on the first tray. At 2.09 seconds the G1’s right hand touches it. At 2.52 seconds its center crosses into the open shopping bag, a *thaila*. Salt, sugar, lime soda and ghee follow. The store checks all five product IDs before the robot closes its arms around the reinforced sides. Ravi’s G1 takes 14 loaded steps and sets the bag down at his counter. At 21.92 seconds the tray starts moving toward him.

These are [measured events from seed 42](film/meta.json). The close-ups show the first 24.75 seconds of a continuous 27-second MuJoCo run. The uncut replay shows all 27 seconds. Different cameras show the same motions. In the [earlier version](../service), gates dropped the order into a basket. Here the store presents one pack at a time and the robot has to move it across the gap.

| Customer | Robot | Items in packing order | Simulated bill |
|---|---|---|---:|
| Ravi | G1-1 | Assam tea, salt, sugar, lime soda, ghee | ₹170 |
| Dev | G1-2 | Masala tea, masala chips, chana dal | ₹119 |
| Kabir | G1-3 | Bhel mix, chilli powder | ₹86 |
| Meera | G1-4 | Filter coffee, bread, instant noodles | ₹136 |
| Asha | G1-5 | Glucose biscuits, sugar, jeera cookies, vermicelli, cardamom | ₹147 |

## Does the robot do the packing?

[Watch both attempts together](../../../gallery/kirana-thaila-compare.mp4). The left side keeps the right arm in its waiting pose. The right side runs the sweep. The initial positions, orders, masses and tray commands match. Look at the pack count while the trays move.

| Seed 42 | Packs entering a bag | Orders delivered | Commands |
|---|---:|---:|---|
| [Tray feed alone](control/meta.json) | 0/18 | [0/5](control/receipts.json) | [Trace](control/controls.npz) |
| [Tray feed and right-hand sweep](film/meta.json) | 18/18 | [5/5](film/receipts.json) | [Trace](film/controls.npz) |

The pack count is measured independently of the permission to lift. Even if a pack fell into the bag without hand contact, it would show up in that count. The controller would then withhold the lift. The control video uses the two rounded collision shapes that together represent one packet. The shop film shows a single wrapper over that same rigid body.

## When the next pack gets in the way

We froze the motion and ran ten new groups of five customers. In a diagnostic replay of Dev’s order 13004, the middle finger swept through the next tray while the first pack was moving. The second pack hit the floor before its turn. The robot left the incomplete bag at the station. We increased the distance between tray centers by 7 cm and repeated the same orders.

The [second-packet trace](second-pack.csv) isolates the affected station. With the narrow feed, the finger touched the waiting packet at 2.31 s and the packet hit the floor at 2.98 s. With the wider feed, it stayed on the tray until the next sweep. The palm made contact at 4.285 s and the packet entered the bag at 4.855 s. This trace samples every 5 ms. The regular bag entry monitor samples every 10 ms.

| Tray spacing and seeds | Packs that entered | Packs delivered | Orders delivered |
|---|---:|---:|---:|
| [15.5 cm, 1300–1308](fresh/trials.csv) | 142/154 | 116/154 | 33/45 |
| [22.5 cm, same nine groups](spaced/trials.csv) | 154/154 | 154/154 | 45/45 |
| [22.5 cm, all ten groups](spaced/trials.csv) | 173/173 | 173/173 | 50/50 |

**Why only 45 pairs?** At the original spacing, [seed 1309](fresh/orders-1309.json) triggered a MuJoCo acceleration warning and clock reset at 7.5825 s. Repeating that group reproduced the reset. The CSV leaves its five verdicts blank and there are no receipts. The wider layout completed [those five orders](spaced/orders-1309.json), so the last row includes them. The second row is a subset of the last row.

In the 45 matched orders, the wider trays increased completed deliveries from **73.3% to 100%**. One missed packet blocks a whole order. That is why 142 packets went into bags at the original spacing and only 116 reached a customer. A [separate live viewer check](live-1400.json) with seed 1400 delivered another 12 packets across five orders at the wider spacing. This single check is outside the table.

These are matched starts with a change to the feed hardware. Wider spacing also changes how far the tray moves in the same time. We chose the change after seeing failures in this set. A fresh shop layout or independently sampled test set would be needed to estimate how well it generalizes. The filmed run uses the original 15.5 cm spacing and is excluded from these counts.

## What the simulation covers

1. **The store prepares the order.** Five customers get two to five distinct product variants each. A [dispatcher](../../../worlds/kirana/counter.py) assigns available stock using the whole batch in advance. Requested packs start first, heaviest first, with extra stock behind them. Positions in the shop are known. The G1 does no visual product recognition or shelf picking.
2. **The arm packs it.** Each tray moves to the same point. A scripted [arm controller](../../../worlds/kirana/thaila.py) uses inverse kinematics to sweep one packet every 2.24 seconds with the right fingers and a rubber palm pad. The bag is a rigid, open carrier with a jute appearance and decorative folded handles. The robot grips its sides. Opening a soft bag, lifting by its handles and tying a knot remain outside this experiment. Product names and prices are illustrative. All goods are standardized 52–106 g packets, including liquids.
3. **The monitor checks each packet.** MuJoCo advances at 400 Hz. We record right-hand contact within 5.7 cm of the tray center along the feed axis. The packet must then move at least 6.5 cm toward the bag and enter in order. Entry uses the packet center in the bag’s local coordinates, sampled at 100 Hz before lift. This permits a corner to protrude. Upstream brushes never earn credit.
4. **The G1 walks and releases.** The pretrained [Lucky Robots walker](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9) balances the robot at 50 Hz. Arm motion and lane steering are scripted. No item is welded to the hand. The [delivery tests](../service#why-two-baskets-tipped) also apply, including matching contents after lift, walking over two meters with the bag, staying upright, releasing and clearing the tray. The powered tray moves toward the assigned guest. People and gestures are illustrative. The simulation ends at the tray, before a person takes the bag.
5. **The shop issues a simulated receipt.** An incomplete or failed order goes to manual review at ₹0. No real payment is made. Each run covers five straight lanes and one batch. No new model training, remote calls or paid inference are required.

## Try a new shift

On the configured Mac, open [Thaila.command](../../../Thaila.command). It uses the 22.5 cm spacing. Use **1–5** to follow a G1, **0** for the overview and **Space** to pause. The live viewer uses simpler graphics than the offline shop film. Use the [existing setup commands](../service#run-a-new-shift) on a fresh checkout.

```sh
export PYTHONPATH=.cache/walk-runtime
.venv/bin/python -m worlds.kirana.service --bagging --seed 42
.venv/bin/python -m worlds.kirana.service --bagging --seed 42 --no-sweep
.venv/bin/python -m worlds.kirana.service --spaced --seed 1300
.venv/bin/python -m worlds.kirana.service_trials --bagging
.venv/bin/python -m worlds.kirana.service_trials --spaced
.venv/bin/python -m worlds.kirana.thaila_diagnostic
```

### Verify the saved controls and rebuild the films

The commands below start at the repository root. Replaying saved controls needs no walking network. The two replay checks compare the integrated final positions and scores with the saved records. For Blender prepare the [store artwork and meshes](../g1) first. Use a new frame directory.

```sh
.venv/bin/python -m unittest worlds.kirana.test_service worlds.kirana.test_thaila
.venv/bin/python -m worlds.kirana.service --replay results/kirana/thaila/film --out runs/kirana/thaila42
.venv/bin/python -m worlds.kirana.service --replay results/kirana/thaila/control
.venv/bin/python -m worlds.kirana.thaila_compare gallery/kirana-thaila-compare.mp4
.venv/bin/python -m worlds.kirana.service_video results/kirana/thaila/film gallery/kirana-thaila-uncut.mp4
blender -b --factory-startup -t 6 --python-exit-code 1 -P studio/render.py -- --run runs/kirana/thaila42 --out frames/kirana/thaila --cams main --width 704 --samples 2 --start 0 --stride 3 --end 987
.venv/bin/python -m worlds.kirana.service_video results/kirana/thaila/film gallery/kirana-thaila.mp4 --shop frames/kirana/thaila/main
```

[Unitree](https://www.unitree.com/opensource) supplied the robot model. [Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge) supplied the walker. [MuJoCo](https://github.com/google-deepmind/mujoco), [ONNX Runtime](https://onnxruntime.ai/), Blender, [Poly Haven](../../pbr-manifest.json), Pillow and FFmpeg power the simulation and films. See the [shop artwork](../../../worlds/kirana/paint.py), [guest staging](../../../worlds/kirana/stage_service.py) and [bag and tray visuals](../../../worlds/kirana/stage_thaila.py).
