"""Compare single universal keys with predictions used as context-specific keys.

Both sides are encoded in complete isolation. A forecast is given only the
modality of its counterpart, never its identity or its content. All modes
can precompute one vector per possible gallery item and query modality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint

from . import audit, spoken, spoken_data, train
from . import overlap_loss as loss
from . import spoken_eval as orig
from .download import digest
from .robot_data import ensure, store


def variants(keys, values, x, y):
    """Two forecasts with shared parameters. No paired rows consumed here."""
    query = values[f"predict_{x}_to_{y}"]
    reverse = values[f"predict_{y}_to_{x}"]
    yield "universal", query, keys[y]
    yield "reciprocal", query, reverse
    yield "component", query, loss.component(keys[y], "rgb" not in (x, y))


def measure(keys, values, d, block):
    orig.measure(keys, values, d, block)
    ranks = {}
    for n, x, y in orig.tasks():
        if not n.startswith("predict_"):
            continue
        a, b, ids = orig.labels(d, x, y)
        for tag, q, k in variants(keys, values, x, y):
            if tag == "universal":
                continue
            query = q.index_select(0, torch.as_tensor(a, device=q.device))
            target = k.index_select(0, torch.as_tensor(b, device=k.device))
            ranks[tag + "_" + n] = orig.gallery(query, target, ids[a], ids[b], block)
    return ranks


def report(d):
    base = {"owner", "phrase", "shared", "alternate"} | {n for n, _, _ in orig.tasks()}
    expected = {
        f"{mode}_{n}"
        for mode in ("reciprocal", "component")
        for n, x, y in orig.tasks()
        if n.startswith("predict_")
    }
    ensure(set(d) == base | expected, "Unexpected rank schema")
    out = {}
    for mode in ("universal", "reciprocal", "component"):
        base_data = {
            k: d[(mode + "_" + k) if mode != "universal" and k.startswith("predict_") else k]
            for k in base
        }
        metrics = orig.report(base_data)
        out[mode] = {
            k: v for k, v in metrics.items() if mode == "universal" or k.startswith("predict_")
        }
    return out


def score(pack, ds, device, batch, block):
    alt = orig.replacement(ds.owner, ds.phrase)
    d = dict(owner=ds.owner, phrase=ds.phrase, shared=ds.shared, alternate=alt)
    with torch.inference_mode():
        keys, values = orig.vectors(pack.model, ds, device, batch, alt)
        d.update(measure(keys, values, d, block))
    return d


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = spoken.load(a.split, a.root)
    for path in a.models:
        pack = load_checkpoint(path, device=device)
        d = score(pack, ds, device, a.batch, a.block)
        dest = a.out / path.stem / (a.split + ".npz")
        store(dest, **d)
        metrics = report(d)
        record = dict(
            model=pack.info["sha256"],
            split=a.split,
            sha256=digest(dest),
            source=digest(spoken_data.INDEX),
            batch=a.batch,
            block=a.block,
            ks=orig.K,
            evaluator=digest(Path(__file__)),
            metrics=metrics,
        )
        dest.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        for mode, table in metrics.items():
            print(
                path.stem,
                a.split,
                mode,
                {
                    k.removeprefix("predict_"): round(100 * v["recall"][0], 3)
                    for k, v in table.items()
                    if k.startswith(("predict", "both"))
                },
                flush=True,
            )
        del pack


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--split", choices=orig.PARTS, default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=spoken_data.ROOT)
    p.add_argument("--out", type=Path, default=audit.ROOT / "overlap")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--block", type=int, default=512)
    run(p.parse_args())
