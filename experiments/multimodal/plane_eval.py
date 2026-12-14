"""Project new room queries with fixed development axes. No updates or test fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiber.multimodal.model import unit

from . import compass, compass_world, plane_fit, streams
from .compass_world import COUNT, ROOT
from .download import digest
from .robot_data import ensure, store
from .train import setup

LOCK = Path("benchmarks/multimodal/frozen/plane.json")


def verify(write=False):
    files = [
        ROOT / "fresh.npz",
        *(ROOT / "axes" / (k + ext) for k in compass.NAMES for ext in (".npz", ".json")),
    ]
    with np.load(files[0], allow_pickle=False) as f:
        compass_world.check(dict(f))
    for name in compass.NAMES:
        path = ROOT / "axes" / (name + ".npz")
        meta = json.loads(path.with_suffix(".json").read_text())
        ensure(
            digest(path) == meta["file"]
            and digest(Path(plane_fit.__file__)) == meta["code"]
            and meta["model"] == digest(Path("models/multimodal") / (name + ".pt"))
            and meta["dev"] == digest(plane_fit.DEV),
            "Modified fit",
        )
        with np.load(path, allow_pickle=False) as params:
            expected = {h + "_" + k for h in plane_fit.HEADS for k in plane_fit.FITS} | {
                "decoder_" + k for k in plane_fit.GUIDED
            }
            ensure(set(params) == expected, "Unexpected planes")
            for k, q in params.items():
                ensure(
                    q.shape == ((192 if k.startswith("decoder") else 128), 2),
                    "Unexpected dimension",
                )
                np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1.0e-9)
    info = dict(
        files={str(k): digest(k) for k in files},
        implementation={
            Path(k).name: digest(k)
            for k in (__file__, plane_fit.__file__, compass_world.__file__, compass.__file__)
        },
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Already started")
        LOCK.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    ensure(info == json.loads(LOCK.read_text()), "Changed projection study")


@torch.inference_mode()
def project(pack, ds, w, ids, idx, params):
    hidden = []

    def capture(module, args, q):
        hidden.append(q[:, 0])

    handle = pack.model.finish.register_forward_hook(capture)
    try:
        result = compass.batch(pack, ds, w, ids, idx)
    finally:
        handle.remove()
    n = 2 * len(ids[idx])
    ensure(len(hidden) == 7, "Wrong number of forecasts")
    x = torch.cat([v.reshape(n, k, -1) for v, k in zip(hidden[1:], compass.SIZES, strict=True)], 1)
    z = unit(pack.model.project(x))
    fields = dict(decoder=x.cpu().double().numpy(), latent=z.cpu().double().numpy())
    for k, t in fields.items():
        check = (t @ t.swapaxes(-1, -2)).reshape(n // 2, 2, 28, 28)
        np.testing.assert_allclose(check, result[k], rtol=2.0e-5, atol=1.0e-5)
    for key, q in params.items():
        data = fields[key.split("_")[0]]
        result[key] = (data @ q).reshape(n // 2, 2, 28, 2)
    return result


def run(device):
    verify()
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = streams.load("speech", "test", device=device, stats={})
    with np.load(ROOT / "fresh.npz", allow_pickle=False) as f:
        w = dict(f)
    old = compass.speech_world.COUNT["test"]
    labels = np.broadcast_to(np.arange(4), (old + COUNT, 4))
    rows, people = compass.speech_control.clips(ds, labels, compass.SEED)
    np.testing.assert_array_equal(
        rows[:old], compass.speech_control.clips(ds, labels[:old], compass.SEED)[0]
    )
    ids = rows[old:]
    _, anon = np.unique(people[old:], return_inverse=True)
    ensure(len(np.unique(rows)) == rows.size, "Reused recordings")
    for name in compass.NAMES:
        path = Path("models/multimodal") / (name + ".pt")
        pack = load_checkpoint(path, device=device)
        with np.load(ROOT / "axes" / (name + ".npz"), allow_pickle=False) as params:
            basis = dict(params)
        blocks = [
            project(pack, ds, w, ids, slice(j, j + compass.BATCH), basis)
            for j in range(0, COUNT, compass.BATCH)
        ]
        output = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        target = ROOT / "out" / (name + ".npz")
        store(target, **output, rows=ids, speaker=anon.reshape(ids.shape).astype(np.int32))
        meta = dict(
            model=digest(path),
            seal=digest(LOCK),
            file=digest(target),
            data=ds.sha256,
            n_test_speakers=int(len(np.unique(anon))),
            torch=str(torch.__version__),
        )
        target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(name, meta["n_test_speakers"], meta["file"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--write", action="store_true")
    choice.add_argument("--eval", action="store_true")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = cli.parse_args()
    if a.eval:
        run(torch.device(a.device))
    else:
        verify(a.write)
