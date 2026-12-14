"""Score the learned and original distances on exactly the same observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fiberjepa import resolution

from . import audit, spoken, spoken_data, train
from . import spoken_eval as orig
from .download import digest
from .robot_data import store

READOUTS = ("learned", "identity")


def measure(keys, values, data, model, mode, block):
    coarse = {k: model.coarse(x) for k, x in keys.items()}
    for name, x, y in orig.tasks():
        a, b, ids = orig.labels(data, x, y)
        q, k = values[name], keys[y]
        if "rgb" in (x, y) and mode == "learned":
            q, k = model.coarse(q), coarse[y]
        query = q.index_select(0, torch.as_tensor(a, device=q.device))
        target = k.index_select(0, torch.as_tensor(b, device=k.device))
        data[name] = orig.gallery(query, target, ids[a], ids[b], block)


@torch.inference_mode()
def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = spoken.load(a.split, a.root)
    alt = orig.replacement(ds.owner, ds.phrase)
    for path in a.models:
        pack = resolution.load(path, device=device)
        keys, pred = orig.vectors(pack.model, ds, device, a.batch, alt)
        for readout in READOUTS:
            data = dict(owner=ds.owner, phrase=ds.phrase, shared=ds.shared, alternate=alt)
            measure(keys, pred, data, pack.model, readout, a.block)
            dest = a.out / path.stem / (a.split + "_" + readout + ".npz")
            store(dest, **data)
            metrics = orig.report(data)
            meta = dict(
                model=pack.info["sha256"],
                parameters=pack.info["count"],
                split=a.split,
                readout=readout,
                sha256=digest(dest),
                source=digest(spoken_data.INDEX),
                batch=a.batch,
                block=a.block,
                ks=orig.K,
                evaluator=digest(Path(__file__)),
                scoring=digest(Path(orig.__file__)),
                metric=digest(Path(resolution.__file__)),
                metrics=metrics,
            )
            dest.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            print(
                path.stem,
                a.split,
                readout,
                {
                    n.removeprefix("predict_"): round(100 * v["recall"][0], 3)
                    for n, v in metrics.items()
                    if n.startswith(("predict_", "both"))
                },
                flush=True,
            )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("models", type=Path, nargs="+")
    q.add_argument("--split", choices=orig.PARTS, default="dev")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("--root", type=Path, default=spoken_data.ROOT)
    q.add_argument("--out", type=Path, default=audit.ROOT / "resolution")
    q.add_argument("--batch", type=int, default=256)
    q.add_argument("--block", type=int, default=512)
    run(q.parse_args())
