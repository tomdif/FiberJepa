"""Fit a training-only reference and an explicit two-by-two visual alternative."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import contrast, integral

from . import compose_eval as ev
from .download import digest
from .robot_data import ensure, store

data = ev.data
ROOT = ev.ROOT.parent / "contrast"
REF = ROOT / "reference.npz"


def fit(device):
    data.precise(device)
    images, links, u, source = data.motion_data()
    chunks = []
    for lo in range(0, len(u), data.BLOCK):
        pair = images[links[:, lo : lo + data.BLOCK].T]
        t, b, c = contrast.encode(torch.as_tensor(pair, device=device).float() / 255)
        chunks.append((b.cpu(), c.cpu(), contrast.moments(t).cpu()))
    b, c, x = [torch.cat(q) for q in zip(*chunks, strict=True)]
    color, axis = contrast.calibration(b, c)
    response, trace = integral.fit_map(
        x, torch.from_numpy(u.mean(1)), (len(u),), ridge=1.0e-5, beta=0.05
    )
    store(
        REF,
        background=color.numpy(),
        contrast=axis.numpy(),
        control=response.numpy(),
        trace=trace.numpy(),
    )
    ensure(len(links[0]) == len(x) == 31202, "Incomplete training inputs")
    meta = dict(
        code=digest(__file__),
        math=digest(contrast.__file__),
        solver=digest(integral.__file__),
        data=digest(data.__file__),
        windows=len(x),
        nonstatic=int((c.norm(dim=-1) > 0).sum()),
        source=source,
        file=digest(REF),
    )
    REF.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, color, axis, response, trace[-1])


def read():
    meta = json.loads(REF.with_suffix(".json").read_text())
    ensure(
        meta["code"] == digest(__file__)
        and meta["math"] == digest(contrast.__file__)
        and meta["solver"] == digest(integral.__file__)
        and meta["data"] == digest(data.__file__)
        and meta["file"] == digest(REF)
        and meta["windows"] == 31202,
        "Different fit",
    )
    with np.load(REF, allow_pickle=False) as f:
        return [torch.from_numpy(f[k]) for k in ("background", "contrast", "control")]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.fit:
        fit(torch.device(a.device))
    print(read())
