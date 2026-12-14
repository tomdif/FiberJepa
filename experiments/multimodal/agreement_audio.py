"""Check a fixed microphone rejection rule using existing paired SoundAct outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint
from fiberjepa.agreement import describe

from . import agreement_fit as fit
from . import audit, streams, synchrony, tables, train
from .download import digest
from .robot_data import ensure, store

MODES = ("full", "wrong_demo", "wrong_time", "reversed_mics")
THRESHOLD = 0.5


@torch.inference_mode()
def evaluate(bundle, heads, ds):
    rows = ds.rows
    episode = ds.data["episode"][rows].cpu().numpy()
    other, rotated = synchrony.substitution(episode)
    choices = torch.stack(
        (
            rows,
            rows[torch.tensor(other, device=rows.device)],
            rows[torch.tensor(rotated, device=rows.device)],
        ),
        1,
    )
    parts = []
    for batches in choices.split(128):
        ids, alt, wrong = batches.unbind(1)
        history = ds.window(ids).history
        mic = history["audio"]
        signals = {
            "full": mic,
            "wrong_demo": synchrony.substitute(ds, alt, mic),
            "wrong_time": synchrony.substitute(ds, wrong, mic),
            "reversed_mics": Signal(synchrony.mirror(mic.values), mic.present, mic.times),
        }
        data = {}
        for mode in MODES:
            item = describe(bundle.model, {**history, "audio": signals[mode]})
            ensure(
                item.kinds.tolist() == [0, 2, 5], "Expected RGB, state, audio in canonical order"
            )
            # A hard decision about this stream only. Never expose which swap was made.
            for k, head in heads.items():
                data[k + "_" + mode] = head(item).softmax(1)[:, -1].cpu().numpy()
        parts.append(data)
    return dict(
        row=rows.cpu().numpy(),
        cluster=episode,
        exchange=choices[:, 1].cpu().numpy(),
        rotate=choices[:, 2].cpu().numpy(),
        **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]},
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(a.model, device=device, sha256=tables.identity(a.model.stem))
    lock = audit.record(audit.PAPER / "frozen" / (a.prefix + ".json"))
    heads = {}
    for k in fit.VARIANTS:
        name = a.prefix + "_" + k
        net, _ = fit.restore(name, a.model.stem, lock[name]["sha256"])
        heads[k] = net.to(device)
    ds = streams.load(
        "soundact", a.split, device=device, stats=bundle.calibration["soundact"].stats
    )
    data = evaluate(bundle, heads, ds)
    dest = fit.ROOT / a.prefix / (a.split + ".npz")
    store(dest, **data)
    meta = dict(
        sha256=digest(dest),
        parent=bundle.info["sha256"],
        source=ds.sha256,
        split=a.split,
        scorer=digest(Path(__file__)),
        heads={n: w["sha256"] for n, w in lock.items()},
    )
    tables.setfile(dest.with_suffix(".json"), meta, not dest.with_suffix(".json").exists())
    print(a.split, {m: float(np.mean(data["predictive_" + m] >= THRESHOLD)) for m in MODES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=audit.MODELS / (fit.PARENT + ".pt"))
    p.add_argument("--prefix", default=fit.PREFIX)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", choices=("dev", "test"), required=True)
    run(p.parse_args())
