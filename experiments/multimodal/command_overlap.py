"""Intersect the information in written goals with motor effects inside one decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass, interchange, plane_eval, plane_fit, streams
from .compass_world import ROOT as ORIGIN
from .download import digest
from .robot_data import ensure, store
from .train import setup

ROOT = ORIGIN.parent / "overlap"
RANDOM = 64
SEED = 390517
BASE = ("motor", "gradient", "combined", "whole", "motor_only", "random_only")
OPTIONS = (*BASE, *(f"null{i}" for i in range(RANDOM)))
LOCK = Path("benchmarks/multimodal/frozen/overlap.json")


def projectors(centers, axes):
    """Fit only to a set of four points. The order of the points is immaterial."""
    x = np.asarray(centers, np.float64)
    if x.ndim != 2 or len(x) != 4 or not np.isfinite(x).all():
        raise ValueError("Four finite centers required")
    _, s, v = np.linalg.svd(x - x.mean(0), full_matrices=False)
    if s[2] <= 1.0e-8 * s[0]:
        raise ValueError("Missing third direction")
    b = v[:3].T
    p = b @ b.T

    def restrict(k):
        return plane_fit.basis((p @ axes["decoder_" + k]).T)

    fits = dict(
        motor=restrict("derivative"),
        gradient=restrict("gradient"),
        combined=restrict("combined"),
        whole=b,
        motor_only=axes["decoder_derivative"],
        random_only=axes["decoder_random"],
    )
    rng = np.random.default_rng(SEED)
    for i in range(RANDOM):
        # Isotropic in ambient space before projection. Sign and ordering of B cancel.
        fits["null" + str(i)] = plane_fit.basis(rng.standard_normal((2, len(p))) @ p)
    return fits


@torch.inference_mode()
def fit(name):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device="cpu")
    model = pack.model
    with np.load(plane_fit.DEV, allow_pickle=False) as f:
        position = (
            pack.calibration["tworoom"]
            .normalize("state", torch.tensor(f["state"]))
            .repeat_interleave(2, 0)
        )
        rgb = torch.tensor(f["images"]).flatten(0, 1)
    words = model.target({"text": Signal.now(encode_text(compass.WORDS, device="cpu"))})
    z = []
    for j in range(0, len(rgb), 32):
        scene = model.observe(
            {
                "state": Signal.now(position[j : j + 32].repeat_interleave(4, 0)),
                "rgb": Signal.now(rgb[j : j + 32].repeat_interleave(4, 0)),
            }
        )
        z.append(
            compass.forecast(model, scene, words.expand(len(rgb[j : j + 32]), -1, -1))["decoder"]
        )
    centers = torch.cat(z).double().mean(0).numpy()
    with np.load(ORIGIN / "axes" / (name + ".npz"), allow_pickle=False) as f:
        params = projectors(centers, f)
    store(ROOT / "axes" / (name + ".npz"), means=centers, **params)
    return params


def seal(write=False):
    plane_eval.verify()
    files = {}
    for name in compass.NAMES:
        if write:
            fit(name)
        target = ROOT / "axes" / (name + ".npz")
        with (
            np.load(target, allow_pickle=False) as x,
            np.load(ORIGIN / "axes" / (name + ".npz"), allow_pickle=False) as f,
        ):
            for k, q in projectors(x["means"], f).items():
                np.testing.assert_allclose(x[k] @ x[k].T, q @ q.T, atol=1.0e-9)
                np.testing.assert_allclose(x[k].T @ x[k], np.eye(x[k].shape[1]), atol=1.0e-9)
        files[name] = digest(target)
    info = dict(
        files=files,
        predecessor=digest(plane_eval.LOCK),
        code=digest(Path(__file__)),
        interchange=digest(Path(interchange.__file__)),
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "tworoom").exists(), "Already evaluated")
        LOCK.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    ensure(info == json.loads(LOCK.read_text()), "Changed overlap test")


def transform(h, t, basis):
    """Apply each orthogonal projection to the SAME within-scene change h -> t."""
    out = []
    for u in basis:
        d = ((t - h) @ u) @ u.T
        out.append(torch.stack([h + d, t - d], 1))
    return torch.stack(out, 1)


@torch.inference_mode()
def evaluate(domain, ds, name):
    device = ds.device
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    model = pack.model
    with np.load(ORIGIN / "out" / (name + ".npz"), allow_pickle=False) as f:
        ids = f["rows"]
    if domain == "tworoom":
        with np.load(ORIGIN / "fresh.npz", allow_pickle=False) as f:
            rgb = torch.tensor(f["images"], device=device).flatten(0, 1)
            pos = (
                pack.calibration[domain]
                .normalize("state", torch.tensor(f["state"], device=device))
                .repeat_interleave(2, 0)
            )
        ids = ids.repeat(2, 0)
    elif domain == "pusht":
        rgb, pos, _, _ = interchange.push_inputs(ds, pack)
    else:
        raise ValueError("Unknown task")
    with np.load(ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        basis = [torch.tensor(f[k], device=device, dtype=torch.float32) for k in OPTIONS]
    words = model.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    states, coordinates = [], []
    for j in range(0, len(rgb), 32):
        sl = slice(j, j + 32)
        n = len(rgb[sl])
        x = pos[sl].repeat_interleave(4, 0)
        scene = model.observe(
            {"state": Signal.now(x), "rgb": Signal.now(rgb[sl].repeat_interleave(4, 0))}
        )
        clips = ds.data["audio"][torch.as_tensor(ids[sl], device=device)].flatten(0, 1)
        cue = model.predict(model.observe({"audio": Signal.now(clips)}), [("text", 0)]).latent[:, 0]
        h, _ = interchange.predictions(model, scene, cue)
        t, _ = interchange.predictions(model, scene, words.repeat(n, 1))
        donor = t.view(n, 4, -1)[:, interchange.REVERSE].flatten(0, 1)
        edited = transform(h, donor, basis)
        pred = interchange.decode(model, scene, edited.flatten(1, 2), x)
        states.append(pred.reshape(n, 4, len(basis), 2, 2).cpu().numpy())
        rows = torch.cat((h.view(n, 4, -1), t.view(n, 4, -1)), 1)
        coord = [torch.nn.functional.pad(rows @ u, (0, 3 - u.shape[1])) for u in basis]
        coordinates.append(torch.stack(coord, 1).cpu().numpy())
    offset, coords = map(np.concatenate, (states, coordinates))
    ref = interchange.ROOT / domain / (name + ".npz")
    with np.load(ref, allow_pickle=False) as d:
        np.testing.assert_array_equal(ids, d["ids"])
        for k, b in (("motor_only", "derivative"), ("random_only", "random")):
            for i, label in enumerate((b, "rest_" + b)):
                np.testing.assert_allclose(
                    offset[:, :, OPTIONS.index(k), i],
                    d["offset"][:, :, interchange.NAMES.index(label)],
                    atol=5.0e-6,
                    rtol=1.0e-5,
                )
    dest = ROOT / domain / (name + ".npz")
    store(dest, offset=offset, coordinates=coords)
    meta = dict(
        model=pack.info["sha256"],
        file=digest(dest),
        reference=digest(ref),
        seal=digest(LOCK),
        conditions=OPTIONS,
        torch=str(torch.__version__),
    )
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, domain, meta["file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    seal(a.fit)
    if a.eval:
        device = torch.device(a.device)
        setup(device, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ds = streams.load("speech", "test", device=device, stats={})
        for name in compass.NAMES:
            for task in interchange.DOMAINS:
                evaluate(task, ds, name)
