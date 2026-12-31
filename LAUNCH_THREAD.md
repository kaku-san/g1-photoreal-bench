# G1-WorldBench · draft for X

Post each numbered paragraph as a reply to the last. The attachment list and source notes below are for the author.

1/ I watched four simulated humanoids turn with a carton between their hands. None dropped it. I thought all four had passed.

Then I checked the force on each palm. All four failed.

2/ The film runs at 30 frames a second. The simulator checks grip 200 times a second.

At 2.550 seconds, the K1’s left palm went from 16.1 N to zero. Five milliseconds later it read 25.4 N. You can miss the whole thing watching the video.

3/ I started with CBWBT, a controller that balances different humanoids without a neural net. I added a free carton and a 90° turn. No welds. Each robot started with the carton between its palms.

The original controller dropped all 60 loaded development cases.

4/ A 5,600-byte feedback patch helped. This clip shows the same H1-2 with and without it.

I picked this example because it worked. It was the only strict sliding pass in 40 tries. The weight inside never hit the end stop.

5/ I nearly reported 15/40. The simulator’s soft limits let the weight slide up to 86.08 mm instead of 70.

I repeated every sliding case with a bounded rail. Passes fell to 1/40. Both versions avoided drops in 28/40. Same controller. Different contact physics.

6/ I tried a faster response to shocks, then added a tiny network trained to warn of grip loss 50 ms ahead.

On 80 new loaded starts, strict passes were

Stock 0
Grip feedback 19
Shock response 24
Shock response + network 21

All 24 came from rigid cartons.

7/ I kept the Booster T1 out of tuning and training. Shock response passed 7/20 on that robot.

The smaller K1 was less encouraging. On new heavy starts it failed the upright check 8/12 times, up from 7/12. I wouldn’t call balance solved.

8/ In another experiment I tried a short test lift before moving a mystery box. Clean transfers went from 449 to 532 per 1,000. Adjusting grip based on the estimated weight gave 528.

In this setup, the extra movement helped more than the estimate.

9/ I also fine-tuned ACT on 80 successful café demos.

On 100 new starts it touched the cup in 69 runs, got a thumb and finger on it together in 19 runs and passed zero. The best hand-written controller landed 91 cups cleanly. Only 84 passed the full test.

10/ I’d vary the contact solver before training another model. Which grip test would you trust on hardware?

Credit to the CBWBT and GMR teams. Sharing with @www1162506 @xie_fengze32905 @Trinkle23897

https://github.com/kaku-san/g1-photoreal-bench

## Attachments

| Post | Asset |
|---|---|
| 1 | [Four independent carries](gallery/cross-load-lineup.mp4) |
| 2 | [First force interruption](gallery/cross-load-gap.png) |
| 4 | [Matched H1-2 pair](gallery/cross-load-compare.mp4) |
| 5 | [Wireframe evidence](gallery/cross-load-wire.png) |
| 6 | [Controller comparison](gallery/cross-load-four-way.png) |
| 8 | [Mystery carton](gallery/mystery.mp4) |

The café film shows a hand-written controller. Leave post 9 as text so the clip cannot be mistaken for an ACT success.

## Verification notes

- The films show **v1**, from [83185b5](https://github.com/kaku-san/g1-photoreal-bench/commit/83185b5). The source of the 15/40 and 1/40 figures is [the archived summary](results/cross_load/summary.json). The paired images show seed 306. The four-robot lineup shows seed 300.
- [Controller freeze f846f78](https://github.com/kaku-san/g1-photoreal-bench/commit/f846f78) · [adapter repair 0c8578f](https://github.com/kaku-san/g1-photoreal-bench/commit/0c8578f) · [network freeze 1f73d1f](https://github.com/kaku-san/g1-photoreal-bench/commit/1f73d1f) · [matched results b57d88e](https://github.com/kaku-san/g1-photoreal-bench/commit/b57d88e). Post 6 uses the fresh panel in [the comparison summary](results/cross_load/v2/summary.json). Both zero-shot and development robots are included.
- [First 30 ACT starts, 27ad009](https://github.com/kaku-san/g1-photoreal-bench/commit/27ad009) · [Full 100 starts, 820c8ab](https://github.com/kaku-san/g1-photoreal-bench/commit/820c8ab) · [ACT contacts](results/cafe_act_contacts.csv) · [Café summary](results/cafe_neural_summary.json). All results are from simulation. The three baseline scores use archived runs.
- [Mystery box results](results/mystery) · [CBWBT](https://github.com/fxxie2/cbwbt_blog) · [GMR](https://github.com/YanjieZe/GMR). Tags are invitations to the discussion and imply no endorsement.
