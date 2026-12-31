"""Order routing and an offline checkout journal. Prices are fictional rupees."""

from collections import Counter


def price_inr(items):
    return sum(10 + item["id"] % 57 for item in items)


def allocate(customers, stations):
    """Reserve each station once. Backtrack if a flexible order blocks a later guest."""
    queue = sorted(customers, key=lambda o: o["arrival"])
    stock = [Counter(v["id"] for v in s["slots"]) for s in stations]

    def assign(j, free):
        if j == len(queue):
            return []
        guest = queue[j]
        need = Counter(v["id"] for v in guest["items"])
        for i in sorted(free):
            if need <= stock[i]:
                rest = assign(j + 1, free - {i})
                if rest is not None:
                    return [
                        {**guest, **stations[i], "total": price_inr(guest["items"])},
                        *rest,
                    ]
        return None

    result = assign(0, set(range(len(stations))))
    if result is None:
        raise ValueError("Insufficient station stock. No order has been charged.")
    return sorted(result, key=lambda o: o["lane"])


def bagged_in_sequence(order, events):
    """Verify hand contact at the presentation point before every bag entry."""
    need = sorted(i["id"] for i in order["items"])
    expected = [v["id"] for v in order["slots"] if v["id"] in need]
    if sorted(expected) != need or [e["sku"] for e in events] != expected:
        return False
    last = order["arrival"]
    for row in events:
        if (
            row["contact_s"] is None
            or row["entered_s"] is None
            or not last <= row["contact_s"] < row["entered_s"]
            or (row["travel_cm"] or 0) < 6.5
        ):
            return False
        last = row["entered_s"]
    return True


def checkout(meta):
    """Verify the complete manifest before issuing any simulated receipt."""
    journal = []
    orders = meta["tickets"]
    if len({o["order"] for o in orders}) != len(orders) or len(
        {o["lane"] for o in orders}
    ) != len(orders):
        raise ValueError("Duplicate assignment")
    for o, r in zip(orders, meta["results"], strict=True):
        if any(o[k] != r[k] for k in ["lane", "guest", "order"]):
            raise ValueError("Mismatched ticket")
        need = sorted(s["id"] for s in o["items"])
        if r["requested"] != need or o["total"] != price_inr(o["items"]):
            raise ValueError("Invalid order")
        when = o["events"]["collect"]
        delivered = bool(
            r["passed"]
            and when is not None
            and (
                not o.get("bagging")
                or (
                    r["checks"].get("bagged_by_hand")
                    and bagged_in_sequence(o, r.get("bagging", []))
                    and r["bagging"][-1]["entered_s"] <= o["events"]["packed"]
                )
            )
            and r["checks"]["items"]
            and r["checks"]["released"]
            and r["checks"]["collected"]
            and need == sorted(r["received"])
        )
        if delivered and not (
            o["arrival"]
            < o["events"]["packed"]
            < o["events"]["lifted"]
            < o["events"]["arrived"]
            < r["release_at"]
            <= when
        ):
            raise ValueError("Impossible event sequence")
        journal.append(
            {
                "guest": o["guest"],
                "lane": o["lane"],
                "order": o["order"],
                "items": [
                    {
                        "sku": v["id"],
                        "name": v["name"],
                        "variant": v["size"],
                        "rupees": price_inr([v]),
                    }
                    for v in o["items"]
                ],
                "remaining_slots": [v["id"] for v in o["slots"] if v["id"] not in need]
                if delivered
                else None,
                "simulation_rupees": o["total"] if delivered else 0,
                "delivered": delivered,
                "strict_pass": r["passed"],
                "status": "received" if delivered else "manual review",
            }
        )
    return sorted(journal, key=lambda row: row["order"])
