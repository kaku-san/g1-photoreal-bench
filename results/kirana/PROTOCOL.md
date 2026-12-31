# Kirana · the cost of moving a shelf

Freeze after two development seeds. Use 100 fresh store seeds 1100–1199. Within each store test ordinary demand and a changed mix, each with the same 320 orders across four strategies. Orders arrive for 3,600 simulated seconds including two surges. Finish any backlog after close. The same five agents start on their own counter pads. The one-second clock includes the entire setup. Customers start ordering immediately.

**Primary measure** is the share of all orders reaching a counter within 120 simulated seconds of arrival. Report median and 90th percentile delivery delay per shift, deliveries by close, robot steps including reset work, robot waiting, restock trips and time to clear the queue. Report mean paired changes versus original with 95% intervals by resampling complete store seeds, independently described for each demand mix. Never treat the 320 orders as independent replications.

- Original keeps the initial store, which groups products by category and randomly assigns slots within that category.
- Popularity optimizes the frequency-weighted average distance to the counter using up to 20 product swaps.
- Baskets adds a co-purchase distance penalty with weight 0.52 per unordered pair, up to 20 swaps.
- Four swaps uses the same basket heuristic with a smaller budget.

Learn from 640 earlier synthetic baskets per layout. The optimizer never sees the new orders, scenario flag or realized robot routes. Household items stay in their own zone. The demand shift redirects 56% of baskets to four specified occasions. Every method must fulfill every order exactly once with no negative stock, overlapping robot cells, edge exchanges or invalid steps. Stop on a failed invariant.

This is a grid-based logistics model. Robots move one cell per second. Picks, refill actions, tote exchanges and counter service have fixed time costs. Motion, grasping and product damage are not simulated. All times, volumes and baskets are assumptions, not a prediction of real kirana performance.

## Follow-up • assigning an order to a robot

After the layout results, keep the basket layout fixed and compare normal dispatch against a rule that favors orders near the free robot's dock. Develop on seeds 3100–3109 in both mixes. Test weights 0, 2, 5, 10, 20 and 40 seconds per horizontal cell spanned (including the dock). Pick the highest mean count served in two minutes subject to mean shift p90 no worse than weight zero, ties favor the lower weight. Freeze the selected rule and run matched seeds 2100–2199. Report both on-time share and tail delays, even if the latter get worse. This is a second experiment, with its own control. It does not change the four-way study.

## Follow-up 2 • what happens to slow orders?

After inspecting longest waits in the dispatch experiment, add one rule. Once a pending order is 180 seconds old, remove its distance penalty and prioritize those overdue baskets in arrival order. No change to replenishment. The rule gives priority, never a guaranteed deadline. Compare the basket layout with ordinary dispatch, proximity dispatch and the new rule on seeds 4100–4199 under both mixes. Report both the share under or equal to 120 seconds and mean of shift maxima. Test for fewer extreme delays, measure the on-time cost. No parameter search on these stores.
