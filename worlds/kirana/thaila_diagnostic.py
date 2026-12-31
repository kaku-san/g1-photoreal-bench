"""Isolate the second packet of order 13004 and record the first two sweep cycles."""

import csv
from pathlib import Path

import mujoco as mj

from .service import HZ, RATE, contact_map, model, observe, plan
from .thaila import PITCH, BagMonitor, BagPolicy, order_stock


def diagnostic(spaced):
    # Keep the sampled masses, SKUs, arrival and walking model. Translate one
    # whole station to y=0 so no neighboring robot can disturb the measurement.
    order = next(o for o in plan(1300) if o["order"] == 13004)
    order["lane"] = 1
    tickets = [order]
    order_stock(tickets, spaced)
    m = model(tickets, bagging=True)
    d = mj.MjData(m)
    pol = BagPolicy(m, tickets, True)
    pol.init(m, d)
    mon = [BagMonitor(m, order)]
    mapper = contact_map(m, mon)
    packet = m.body("item1").id
    for k in range(HZ * 6):
        if k % (HZ // RATE) == 0:
            pol.act(m, d, k / HZ, mon)
        mj.mj_step(m, d)
        observe(d, k, mon, mapper)
        if k % 2:
            continue
        contacts = set()
        for a, b in d.contact.geom.tolist():
            u, v = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if packet in (u, v):
                contacts.add(m.body(u if packet == v else v).name)
        x, y, z = d.xpos[packet]
        yield [
            order.get("pitch", PITCH),
            k / HZ,
            order["slots"][1]["id"],
            round(float(x), 5),
            round(float(y), 5),
            round(float(z), 5),
            " ".join(sorted(contacts)),
            order["slots"][1]["id"] in mon[0].inside(d),
        ]


if __name__ == "__main__":
    with Path("results/kirana/thaila/second-pack.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "tray_pitch_m",
                "time_s",
                "sku",
                "x_m",
                "y_m",
                "z_m",
                "touching_bodies",
                "inside_bag",
            ]
        )
        for wide in (False, True):
            writer.writerows(diagnostic(wide))
