"""Apply the frozen scalar component independently, without the JEPA or fitted context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import audit, outside, outside_data, prior
from .download import digest
from .robot_data import ensure, store

IDENTITY = "50ba7553c685a00fc9232abc5d24a82c9883b74be8b63781c1e6bfadd84e8f95"


@torch.inference_mode()
def estimate(m, x, t):
    output = []
    steps = torch.tensor(outside.HORIZONS)
    for idx in t.split(128):
        data = outside.histories(x, idx)
        values = data.transpose(1, 2).reshape(-1, outside.HISTORY)
        times = torch.arange(1 - outside.HISTORY, 1).expand_as(values)
        change = m.changes(values, values.isfinite(), times, steps)
        output.append(change.reshape(len(idx), x.size(1), -1).transpose(1, 2))
    return torch.cat(output)


def run(part, root, out):
    name = prior.NAME
    m = prior.load(audit.MODELS / (name + ".pt"), IDENTITY)
    for key, spec in audit.record(outside_data.INDEX).items():
        x = torch.from_numpy(outside_data.load(key, root))
        dest = out / name / part / (key + ".npz")
        f = dest.with_suffix(".json")
        origins = torch.cat([q for _, _, q in outside.groups(x, part)])
        delta = estimate(m, x, origins)
        truth = outside.changes(x, origins)
        observed = truth.isfinite().all((1, 2))
        squared = (truth[observed] - delta[observed]).square().mean(-1)
        store(
            dest,
            origin=origins[observed].numpy().astype("<i4"),
            squared=squared.numpy().astype("<f4"),
        )
        info = dict(
            name=key,
            split=part,
            series=spec["sha256"],
            model=IDENTITY,
            implementation={**outside.source(), "scalar": digest(Path(__file__))},
            ledger=digest(dest),
        )
        if f.exists():
            ensure(audit.record(f) == info, "Different prior record")
        else:
            with f.open("x") as h:
                h.write(json.dumps(info, indent=2) + "\n")
        print(key, len(squared), np.sqrt(squared.double().mean(0).numpy()).round(5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--root", type=Path, default=outside_data.ROOT)
    p.add_argument("--output", type=Path, default=outside.FOLDER)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.split, a.root, a.output)
