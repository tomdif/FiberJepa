"""Replay the RGB state machine on recorded observations and classify repeated attempts."""

from __future__ import annotations

import csv
import io
from collections import Counter

import numpy as np
import torch

from experiments.replication.design import COUNT
from experiments.transfer.records import read, require
from fiber.pro.model import initial, next_state

from .corner_report import verify_npz
from .corner_set import END
from .gap_report import LEDGER, audit, params, table_rows
from .rescue import FOLDER, SELECT, TRIALS, Turn
from .rescue_report import OUT

HEADER = (
    "policy",
    "pair",
    "start",
    "hold",
    "attempts",
    "inactive",
    "approach",
    "slide",
    "switch",
    "pry",
)


@torch.no_grad()
def extract(items, params):
    obs, actions, brake, masks, goal, geometry = [
        torch.from_numpy(np.concatenate([file[k] for file in items]))
        for k in ("observation", "actions", "brake", "override", "goal", "geometry")
    ]
    require(obs.shape == (len(SELECT) * COUNT, END, 6), "RGB estimate shape")
    rule = Turn(len(obs), "cpu", **params)
    # Event logic reads only the current pose, goal and outline. The kernel
    # converts the chosen stage to a commanded position, which is discarded
    # here. Supply a zero matrix and advance on the actions actually taken.
    kernel = torch.zeros(4, 2, 2)
    events = []
    x = None
    for t in range(END):
        x = initial(obs[:, t]) if t == 0 else next_state(x, obs[:, t], actions[:, t - 1])
        _, use = rule.command(x, goal, geometry[:, 2:10], kernel, actions[:, t], brake[:, t])
        require(torch.equal(use, masks[:, t]), "Unmatched phase")
        events.append(rule.phase.clone())
    phases = torch.stack(events, 1)
    counts = torch.stack([(phases == phase).sum(1) for phase in range(5)], -1)
    return torch.cat([rule.usage[:, None], counts], -1).numpy()


def collect(root):
    ledger = read(LEDGER / "tempo-rescue.json")["files"]
    seen = set()
    items = [
        verify_npz(root / FOLDER.name / "mix_s0" / f"trial{i:02d}.npz", ledger, seen)
        for i in range(len(SELECT))
    ]
    counts = extract(items, TRIALS["mix"]).reshape(len(SELECT), COUNT, -1)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for j, pair in enumerate(SELECT):
        for i, row in enumerate(counts[j]):
            writer.writerow(("mix", pair, i, items[j]["hold"][i], *row))
    return buf.getvalue()


def summarize(records):
    values = table_rows(records, HEADER, SELECT, ["mix"])["mix"].reshape(-1, 7)
    with (OUT / "cases.csv").open() as f:
        ref = np.array(
            [[int(r["hold"]), int(r["active"])] for r in csv.DictReader(f) if r["policy"] == "mix"]
        )
    hold, tries = values[:, :2].T
    require(
        np.array_equal(ref[:, 0], hold) and np.array_equal(ref[:, 1], END - values[:, 2]),
        "Different trace",
    )
    require((values[:, 2:] >= 0).all() and (values[:, 2:].sum(1) == END).all(), "Phases")
    require(((tries >= 0) & (tries <= 4)).all(), "Attempt count")
    result = {}
    for label, mask in (("hit", hold > 0), ("miss", hold < 0)):
        x = values[mask]
        require(len(x) > 0, "Empty group")
        result[label] = dict(
            rows=len(x),
            attempts={str(k): int(n) for k, n in sorted(Counter(x[:, 1]).items())},
            phase_steps=dict(zip(HEADER[5:], x[:, 2:].sum(0).tolist(), strict=True)),
            median_active=float(np.median(END - x[:, 2])),
            ever_pry=int((x[:, -1] > 0).sum()),
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(audit(OUT / "phases", params(__doc__), collect, summarize))
