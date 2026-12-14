"""Test a sign change orthogonal to the direction plane on the frozen turn task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiberjepa import compass as geometry

from . import command_overlap as co
from . import compass, interchange, turn_fit, turn_world
from . import turn_eval as ev
from .download import digest
from .robot_data import ensure, store
from .train import setup

ROOT = turn_world.ROOT.parent / "parity"
LOCK = Path("benchmarks/multimodal/frozen/parity.json")
ORIENT = ("motor", "combined", "cycle")
CYCLES = tuple("order_" + "".join(map(str, c)) for c in geometry.CYCLES)
RULES = (
    *(k + suffix for k in ORIENT for suffix in ("", "_flip", "_swap", "_swap3", "_parity")),
    "gradient_order",
    "named",
    "affine",
    "snap",
    *CYCLES,
)


def frames(name, device):
    with np.load(co.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        pts = f["means"]
    with np.load(turn_world.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        motor, gradient = f["motor"], f["gradient"]
    mats = {}
    orders = {}
    for method, field in [("motor", motor), ("combined", gradient)]:
        q = geometry.plane(pts, field)
        mats[method] = geometry.Compass.from_axes(pts, q, device=device)
        orders[method] = geometry.recover(pts, q)
    mats["cycle"] = geometry.Compass.ordered(pts, orders["motor"], device=device)
    mats["gradient_order"] = geometry.Compass.ordered(pts, orders["combined"], device=device)
    mats["named"] = geometry.Compass.ordered(pts, (0, 2, 1, 3), device=device)
    for k, order in zip(CYCLES, geometry.CYCLES, strict=True):
        mats[k] = geometry.Compass.ordered(pts, order, device=device)
    return mats, orders, pts


def verify(write=False):
    turn_fit.verify()
    data = dict(
        parent=digest(turn_fit.LOCK),
        code=digest(Path(__file__)),
        operation=digest(geometry.__file__),
        models={},
    )
    for name in compass.NAMES:
        mats, orders, pts = frames(name, "cpu")
        out = ROOT / "axes" / (name + ".npz")
        arrays = {k: c.frame.numpy() for k, c in mats.items()}
        arrays.update(centers=pts, orders=np.asarray(list(orders.values()), np.int32))
        if write:
            store(out, **arrays)
        with np.load(out, allow_pickle=False) as f:
            for k, v in arrays.items():
                if k in ("centers", "orders"):
                    np.testing.assert_array_equal(f[k], v)
                else:
                    a = f[k]
                    # Use the oriented quarter turn itself, independent of normal sign and phase.
                    for basis in (v, a):
                        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1.0e-6)

                    def matrix(b):
                        return (
                            b[:, [0]] @ b[:, [1]].T
                            - b[:, [1]] @ b[:, [0]].T
                            - b[:, [2]] @ b[:, [2]].T
                        )

                    np.testing.assert_allclose(matrix(a), matrix(v), atol=1.0e-6)
        data["models"][name] = digest(out)
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Test already started")
        LOCK.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    ensure(json.loads(LOCK.read_text()) == data, "Changed preparation")


def load_frames(name, device):
    with np.load(ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        pts = f["centers"]
        origin = torch.as_tensor(pts.mean(0), device=device, dtype=torch.float32)
        mats = {
            k: geometry.Compass(origin, torch.tensor(f[k], device=device))
            for k in f
            if k not in ("centers", "orders")
        }
        order = f["orders"][0]
    # In the learned cycle frame the affine baseline can interpolate all four points exactly.
    center = (pts - pts.mean(0)) @ mats["cycle"].frame.cpu().numpy()
    factors = {}
    for step in ev.STEPS:
        target = np.empty(4, int)
        target[order] = np.roll(order, -step)
        move = np.linalg.lstsq(center, center[target], rcond=None)[0]
        np.testing.assert_allclose(center @ move, center[target], atol=1.0e-8)
        factors[step] = [
            torch.as_tensor(z, device=device, dtype=torch.float32)
            for z in (center, center[target], move)
        ]
    return mats, factors


def transform(h, t, step, mats, factors):
    out = {}
    for key, c in mats.items():
        if key not in ORIENT:
            out[key] = c.turn(h, step)
            continue
        out[key] = c.turn(h, step, flip=False)
        out[key + "_flip"] = c.turn(h, step)
        out[key + "_swap"] = interchange_change(h, t, c.frame[:, :2])
        out[key + "_swap3"] = interchange_change(h, t, c.frame)
        out[key + "_parity"] = interchange_change(h, t, c.frame[:, 2:])
    c = mats["cycle"]
    v = c.encode(h)
    orig, after, affine = factors[step]
    out["affine"] = h + (v @ affine - v) @ c.frame.T
    nearest = (v[:, None] - orig).square().sum(-1).argmin(-1)
    out["snap"] = h + (after[nearest] - v) @ c.frame.T
    return torch.stack([out[k] for k in RULES], 1)


def interchange_change(h, t, q):
    return h + ((t - h) @ q) @ q.T


@torch.inference_mode()
def batch(pack, ds, w, ids, sl, mats, factors):
    cfg = pack.calibration["tworoom"]
    m = pack.model
    d = ds.device
    img = torch.tensor(w["images"][sl], device=d).flatten(0, 1)
    state = cfg.normalize("state", torch.tensor(w["state"][sl], device=d)).repeat_interleave(2, 0)
    audio = ds.data["audio"][torch.as_tensor(ids[sl], device=d)].flatten(0, 1)
    cue = m.predict(m.observe({"audio": Signal.now(audio)}), [("text", 0)]).latent[:, 0]
    cue = cue.reshape(len(img) // 2, 4, -1).repeat_interleave(2, 0).flatten(0, 1)
    text = m.target({"text": Signal.now(encode_text(compass.WORDS, device=d))}).repeat(len(img), 1)
    current = state.repeat_interleave(4, 0)
    scene = m.observe(
        {"rgb": Signal.now(img.repeat_interleave(4, 0)), "state": Signal.now(current)}
    )
    h, _ = interchange.predictions(m, scene, cue)
    t, _ = interchange.predictions(m, scene, text)
    values = []
    for step, order in zip(ev.STEPS, ev.ORDER, strict=True):
        donor = t.reshape(-1, 4, t.shape[1])[:, list(order)].flatten(0, 1)
        edited = transform(h, donor, step, mats, factors)
        pred = interchange.decode(m, scene, edited, current)
        values.append(pred.reshape(len(img), 4, len(RULES), 2))
    codes = torch.stack([mats[k].encode(torch.stack([h, t], 1)) for k in ORIENT], 1)
    return dict(
        values=torch.stack(values, 1).cpu().numpy(),
        coords=codes.reshape(len(img), 4, len(ORIENT), 2, 3).cpu().numpy(),
    )


def evaluate(ds, name, w):
    ref = ev.ROOT / "out" / (name + ".npz")
    receipt = json.loads(ref.with_suffix(".json").read_text())
    ensure(digest(ref) == receipt["file"] and receipt["data"] == ds.sha256, "Changed speech test")
    pack = load_checkpoint(
        Path("models/multimodal") / (name + ".pt"), device=ds.device, sha256=receipt["model"]
    )
    cfg = load_frames(name, ds.device)
    with np.load(ref, allow_pickle=False) as r:
        ids = r["rows"]
        results = [batch(pack, ds, w, ids, slice(i, i + 16), *cfg) for i in range(0, len(ids), 16)]
        data = {k: np.concatenate([b[k] for b in results]) for k in results[0]}
        baseline = r["values"]
        for field in ("motor", "combined", "motor_swap", "combined_swap"):
            np.testing.assert_allclose(
                data["values"][..., RULES.index(field), :],
                baseline[..., ev.METHODS.index(field), :],
                atol=7.0e-6,
                rtol=1.0e-5,
            )
    dest = ROOT / "out" / (name + ".npz")
    store(dest, **data)
    info = dict(
        model=pack.info["sha256"],
        file=digest(dest),
        ref=digest(ref),
        seal=digest(LOCK),
        methods=RULES,
        torch=str(torch.__version__),
    )
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, info["file"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--eval", action="store_true")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = cli.parse_args()
    verify(a.write)
    if a.eval:
        device = torch.device(a.device)
        setup(device, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ds = ev.streams.load("speech", "dev", device=device, stats={})
        with np.load(ev.ROOT / "rooms.npz", allow_pickle=False) as w:
            worlds = dict(w)
        for name in compass.NAMES:
            evaluate(ds, name, worlds)
