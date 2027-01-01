"""One decision at the first difference in proposed commands, based only on predicted costs."""

import numpy as np

METHODS = ["tempo", "paired", "majority", "rectangle", "margin"]


def approve(cost, offers):
    scores = np.asarray(offers, dtype=np.float64)
    assert scores.shape == (8,) and np.isfinite(scores).all() and np.isfinite(cost) and cost > 0.0
    k = int(scores.argmin())
    win = scores < cost
    # Rows are normal and increased magnitude. The four columns are
    # half, three-quarter, one-and-a-half and double speed.
    grid = win.reshape(2, 4)
    block = k % 4 // 2
    return dict(
        tempo=bool(win[k]),
        paired=bool(grid[:, k % 4].all()),
        majority=bool(win.sum() > 4),
        rectangle=bool(grid[:, 2 * block : 2 * block + 2].all()),
        margin=bool(scores[k] <= 0.8 * cost),
    )


def decision(events):
    for i, event in enumerate(events):
        if event["use"] and not event["same"]:
            return i, approve(event["cost"][1], event["offer"])
    return None, {name: False for name in METHODS}
