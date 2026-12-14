"""One robust solve across written, audible, visual and motor constraints."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import integral as op

from . import moment_data, speech_world
from .download import digest
from .robot_data import ensure, store

data = moment_data.old
ROOT = data.MODELS.parent.parent / "results/multimodal/integral"
MODELS = data.MODELS / "integral"
MODES = ("linked", "direct", "motion", "language", "permuted", "frozen", "raw")
KINDS = ("rgb", "action", "text", "audio", "extra")
RIDGE = 1.0e-4
DELTA = 0.05
STEPS = 8
SEED = 424607
WIDTH = 778


def measure(kind, raw, device, shuffled=False):
    out = []
    for i in range(0, len(raw), data.BLOCK):
        x = torch.as_tensor(raw[i : i + data.BLOCK], device=device).float()
        if kind == "rgb":
            x = x / 255
        elif kind == "audio":
            x = x[..., None] / 255
        elif kind == "text":
            x = x[:, None, :, None] / 256
        elif kind in ("action", "extra"):
            x = x[:, None]
        else:
            raise ValueError(kind)
        n = x.size(1) * x.size(2)
        idx = (
            torch.randperm(n, generator=torch.Generator().manual_seed(SEED + n)).to(device)
            if shuffled
            else None
        )
        out.append(op.integrals(x, permutation=idx))
    return torch.cat(out)


def combine(mode, full, integrated):
    ensure(full.size(-1) == 768 and integrated.size(-1) == 9, "Unexpected observation")
    z = full * 0 if mode == "raw" else full
    r = integrated * 0 if mode == "frozen" else integrated
    return torch.cat((z, r, torch.ones_like(z[..., :1])), -1).double()


def rows(sensor, d, mode):
    """One pair of unknown command coordinates per feature."""
    words = d["spoken"]
    a = sensor["action"]
    delta = sensor["rgb"][d["links"][1]] - sensor["rgb"][d["links"][0]]
    text = sensor["text"]
    voice = sensor["audio"]
    more = sensor["extra"]
    y = d["program"]
    axis = torch.as_tensor(speech_world.AXES, device=y.device)
    ts = axis.repeat(2, 1)
    same = mode != "direct"
    groups = []
    if mode != "language":
        groups.extend(
            (
                (a, y),
                (delta - a if same else delta, torch.zeros_like(y) if same else y),
                (more, d["random_program"]),
            )
        )
    if mode != "motion":
        groups.extend(
            (
                (text, ts),
                (
                    voice - text[words] if same else voice,
                    torch.zeros_like(axis[words % 4]) if same else axis[words % 4],
                ),
            )
        )
    return (
        torch.cat([t for t, _ in groups]),
        torch.cat([b for _, b in groups]),
        tuple(len(t) for t, _ in groups),
    )


def setting(name, mode):
    return dict(
        parent=name,
        mode=mode,
        code=digest(__file__),
        math=digest(op.__file__),
        ridge=RIDGE,
        beta=DELTA,
        steps=STEPS,
        width=WIDTH,
    )


def load(name, mode):
    path = MODELS / (name + "_" + mode + ".npz")
    meta = json.loads((ROOT / "train" / (path.stem + ".json")).read_text())
    ensure(meta["model"] == digest(path) and meta["spec"] == setting(name, mode), "Mismatched map")
    with np.load(path, allow_pickle=False) as z:
        coef = torch.tensor(z["coef"])
    ensure(coef.shape == (WIDTH, 2) and torch.isfinite(coef).all(), "Invalid coefficients")
    return coef


def run(device):
    data.precise(device)
    imgs, links, commands, _ = data.motion_data()
    audio, labels, _, _ = data.word_data(device)
    words = data.encode_text(data.WORDS, device=device)
    bank = dict(rgb=imgs, action=commands, text=words, audio=audio, extra=data.extra())
    measures = [
        {k: measure(k, x, device, shuffled) for k, x in bank.items()} for shuffled in (False, True)
    ]
    for name in data.NAMES:
        d, receipt = moment_data.read(name, "spatial", device)
        np.testing.assert_array_equal(d["spoken"].cpu(), labels)
        np.testing.assert_array_equal(d["links"].cpu(), links)
        for mode in MODES:
            integrated = measures[int(mode == "permuted")]
            sensor = {k: combine(mode, d[k], integrated[k]) for k in KINDS}
            x, y, counts = rows(sensor, d, mode)
            coef, trace = op.fit_map(x, y, counts, ridge=RIDGE, beta=DELTA, steps=STEPS)
            trace = trace.cpu().numpy()
            ensure(
                np.isfinite(trace).all() and np.all(np.diff(trace[:, 0]) <= 1.0e-9),
                "Regressed solve",
            )
            stem = name + "_" + mode
            dest = MODELS / (stem + ".npz")
            store(dest, coef=coef.cpu().numpy())
            meta = dict(
                spec=setting(name, mode),
                cache=receipt,
                model=digest(dest),
                counts=counts,
                trace=trace.tolist(),
                parameters=coef.numel(),
            )
            path = ROOT / "train" / (stem + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(meta, indent=2) + "\n")
            print(stem, np.round(trace[-1], 5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(torch.device(p.parse_args().device))
