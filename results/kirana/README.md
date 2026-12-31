# नुक्कड़ किराना स्टोर · Nukkad Kirana

[**Five G1s fulfil customer orders**](service) · [Inside the shop](../../gallery/kirana-orders.mp4) · [Uncut order log](../../gallery/kirana-orders-uncut.mp4)

[**Five G1s walk to pickup**](walk) · [Watch the walk](../../gallery/kirana-walk.mp4) · [Standing transfers](g1) · [Five-robot video](../../gallery/kirana-g1-audit.mp4) · [Close-ups](../../gallery/kirana-g1.mp4)

## Separate grid scheduling study

**A customer asks for Assam tea. Five robots share narrow aisles. Should a free robot take the oldest order or whichever basket is closest?**

[Watch the 13-second tea run](../../gallery/kirana.mp4) · [Download the offline simulator](https://github.com/kaku-san/g1-photoreal-bench/raw/refs/heads/main/results/kirana/index.html) · [Study protocol](PROTOCOL.md) · [Source](../../worlds/kirana)

[![Nukkad Kirana with shelf B5 highlighted for Assam tea](../../gallery/kirana.png)](../../gallery/kirana.mp4)

Save `index.html` and open it in a browser. No server, login or model needed. The simulator starts during the first rush. Search for **Assam tea**, select **Order**, and follow the robot. Hit **+ 10 orders** to build a queue, or **Restart** to watch the shelves move. Switch strategies and press **Finish shift** to compare the same store. Changing strategy resets any custom orders.

In the video, store 2100 receives an extra order at 11 minutes and 32 seconds into the shift. Robot 1 picks regular Assam tea from B5 and delivers it 35 simulated seconds later. The replay runs at 5×. This custom order is excluded from the studies below.

## What we found

**Choosing which order to take made a bigger difference than moving stock.** Sending robots to nearby orders helped many people get served quickly. A few customers were left waiting much longer. Giving old orders priority recovered much of that lost time.

These are three separate paired experiments with **1,800 simulated shifts and 576,000 order fulfillments** in total. There are 192,000 distinct order instances before replaying them across strategies. Each table compares the same layouts and arrivals within a study. Practice runs are separate.

### 1 · Is it worth changing the shelves?

100 stores × 2 mixes × 4 strategies. Percent of 320 orders per shift delivered in at most 120 seconds. Customers can order during setup.

| Shelf strategy | Regular | Changed mix | Mean setup |
|---|---:|---:|---:|
| Original | 37.9% | 40.3% | 0 s |
| Popular items near counter | 43.6% | 42.2% | 257 s |
| Group items bought together | **46.3%** | **45.2%** | 241 s |
| Same idea with only four swaps | 40.9% | 43.4% | 64 s |

Grouping beat the starting layout in all 100 regular stores and 94 with changed demand. The mean paired improvement was 8.44 percentage points (95% interval 7.80–9.09) and 4.91 points (4.24–5.60) respectively. Each store used 640 earlier synthetic baskets to estimate popularity and co-purchases. Up to 20 exchanges were allowed. Each exchange cost three shelf stops and a return to the dock.

[800 shift records](shifts.csv) · [Full summary and intervals](summary.json)

### 2 · Can a short rule beat the ordinary queue?

Inspired by [Jiayi Weng’s pen-spinning post](https://x.com/Trinkle23897/status/2137789994047852852) and [his robotics write-up](https://trinkle23897.github.io/beating-neural-nets/#robotics), we used simulation to develop a small reusable program. His example concerns dexterity. Our experiment tests a different idea in logistics. We wrote the formula, tried six weights on 20 practice shifts each and froze the winner before testing. No pen controller, neural policy or live model calls are involved.

Imagine an order that spans three horizontal cells from a robot’s counter. At the selected weight of 40 seconds per cell, its penalty is 120. After 50 seconds of waiting its score falls to 70. A nearby order one cell away scores 40 on arrival, so it can go first. A low score wins. This penalty sets priority only. Robots still spend one second per grid step.

| Demand | Dispatch on the same grouped shelves | Within 2 min | Median wait | Longest wait |
|---|---|---:|---:|---:|
| Regular | Arrival order | 46.0% | 132 s | 383 s |
| Regular | Proximity and age | **71.2%** | 67 s | 515 s |
| Changed | Arrival order | 45.1% | 136 s | 349 s |
| Changed | Proximity and age | **69.2%** | 72 s | 482 s |

On 100 fresh stores per mix, the two-minute share rose by 25.30 points (24.59–26.00) and 24.03 points (23.39–24.64). The average longest wait rose by more than two minutes in both. A robot can start a restock trip if a priority order is missing an item. The horizontal distance estimate ignores vertical travel, congestion and item weight.

[Weight search](search.csv) · [Chosen weight](choice.json) · [400 shift records](dispatch.csv) · [Summary](dispatch.json)

### 3 · Give customers waiting three minutes priority

We removed the distance penalty for orders already waiting three minutes in the queue. A free robot considers those first, oldest first. Stock shortages and busy robots can still delay them.

| Demand | Dispatch | Within 2 min | Longest wait | Orders over 5 min per shift |
|---|---|---:|---:|---:|
| Regular | Arrival order | 46.1% | 375 s | 18.70 |
| Regular | Proximity and age | **71.8%** | 512 s | 21.35 |
| Regular | Add wait priority | 63.7% | **349 s** | **10.19** |
| Changed | Arrival order | 45.6% | 349 s | 10.26 |
| Changed | Proximity and age | **69.5%** | 490 s | 20.93 |
| Changed | Add wait priority | 61.8% | **331 s** | **5.86** |

For a shop trying to avoid very long waits, I would pick the last rule. On regular demand it cut orders taking over five minutes roughly in half versus proximity alone. It cost about eight percentage points of two-minute deliveries. This third study used another 100 fresh stores per mix.

[600 shift records](guard.csv) · [Summary](guard.json) · [Dispatch rules](../../worlds/kirana/dispatch.js)

## What happens inside the simulation?

- The fictional shop stocks 100 products in five pack sizes each. A bay holds 20 product slots. The household section stays separate. The signs show original sections. The search marker uses the actual rearranged slot. Decorative packets illustrate the shop.
- Each order has 2–5 products sampled around occasions such as poha, chai and dosa. Both mixes include two bursts in a one-hour window. Changed demand redirects 56% of basket draws toward late shifts, sweets, rainy chai and quick bites. These are invented distributions.
- Five grid robots each have their own counter pad. They use a time-aware A* route planner that reserves cells and rejects head-on swaps. A nearest-stop heuristic favors heavy packs earlier and fragile items later. Handling takes fixed time. Every product starts with ten units. The shop reserves stock when assigning an order. A refill returns ten units after a dedicated stockroom trip.
- The shift continues until every order is delivered. The score includes waiting, picking and counter time. Longest wait is the mean of the worst order in each shift. Median uses the upper middle observation. Intervals use 10,000 paired bootstrap resamples of whole store seeds. Identical order streams and starting layouts are checked within each comparison. Code checks for overlapping robots, invalid moves, edge exchanges, stock errors and missing deliveries.
- This measures scheduling and routes given perfect inventory and location data. Human movement, G1 balance, grasp success, shelf recognition, product damage, payment and last-mile delivery are outside the model. No real shop data, commercial throughput claims or VLA performance claims. The five robots are simulated grid agents.

## Reproduce from the repository root

Node.js 22+ runs the simulation with no packages. Python 3 with NumPy builds the summaries. The browser bundle uses the exact same JavaScript engine.

```sh
node worlds/kirana/test.js            # 36 sample replays against the archive
node worlds/kirana/bench.js           # 800 layout shifts
node worlds/kirana/search.js          # practice and freeze the weight
node worlds/kirana/search.js test     # 400 dispatch shifts
node worlds/kirana/guard.js           # 600 wait-priority shifts
python3 worlds/kirana/report.py
python3 worlds/kirana/build.py
```

Optional browser checks and silent replay capture require Python Playwright, Chrome and FFmpeg. Use a fresh output filename to preserve the published movie.

```sh
python3 worlds/kirana/browser_test.py
python3 worlds/kirana/browser_test.py film
ffmpeg -framerate 15 -i .cache/kirana-tea/%04d.jpg -pix_fmt yuv420p -c:v libx264 -crf 18 -movflags +faststart .cache/tea.mp4
```
