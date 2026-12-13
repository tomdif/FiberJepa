"""Compare first-hit times after changing a frozen adapter on identical test draws."""

from __future__ import annotations

import argparse
import csv
import io

import numpy as np

from .analyze_adapters import HERE, cases, decode_first, records, verify

PARENTS = {"chart": "bridge", "delta": "chart"}


def paired(a, b, limit):
    verify(a.shape == b.shape and a.ndim == 1, "Unequal samples")
    yes = (a > 0) & (a <= limit)
    before = (b > 0) & (b <= limit)
    both = yes & before
    return dict(
        total=len(a),
        current=int(yes.sum()),
        previous=int(before.sum()),
        gains=int((yes & ~before).sum()),
        losses=int((before & ~yes).sum()),
        earlier=int((both & (a < b)).sum()),
        later=int((both & (a > b)).sum()),
        same=int((both & (a == b)).sum()),
        neither=int((~yes & ~before).sum()),
    )


def render(name):
    parent = PARENTS[name]
    a, b = (decode_first(k, *records(k))[0] for k in (name, parent))
    verify(a.keys() == b.keys(), "Different test settings")
    table = io.StringIO()
    writer = None
    for panel, current in a.items():
        shapes = np.asarray([k[1] for k in cases(panel)])
        for shape in ["all", *dict.fromkeys(shapes)]:
            m = np.ones(len(current), bool) if shape == "all" else shapes == shape
            for t in range(5, 101, 5):
                row = dict(
                    adapter=name,
                    previous_adapter=parent,
                    setting=panel,
                    shape=shape,
                    cap=t,
                    **paired(current[m], b[panel][m], t),
                )
                if writer is None:
                    writer = csv.DictWriter(table, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    return table.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=list(PARENTS))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = render(args.name)
    path = HERE / f"{args.name}-switches.csv"
    if args.write:
        with path.open("x") as f:
            f.write(result)
    verify(path.read_text() == result, "Different first hits")
    print("Verified", len(result.splitlines()) - 1, "paired summaries", args.name)
