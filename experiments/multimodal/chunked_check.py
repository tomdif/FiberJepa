"""Compare retained activations, forecasts, gradients and one clipped AdamW step."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.training import chunked

from . import audit, freeze, protocol, train
from .download import digest
from .robot_data import ensure

LENGTHS = (16, 64, 256)
BLOCKS = dict(rgb=8, wrist=8, audio=8, text=8, state=64, touch=64, action=64)
REQUESTS = [
    ("rgb", 8),
    ("wrist", 8),
    ("state", 1),
    ("state", 8),
    ("touch", 4),
    ("action", 1),
    ("audio", 8),
    ("text", 0),
]
ROOT = audit.PAPER / "chunked"


def fixture(t):
    """Two asynchronous events with all seven adapters active and intermittent losses."""
    g = torch.Generator().manual_seed(988107 + t)

    def uniform(*shape):
        return torch.randint(-128, 128, (2, *shape), generator=g).float() / 128

    obs = {}
    for k, c in (("rgb", 3), ("wrist", 3), ("audio", 2)):
        n = t // 2 if k == "audio" else t
        x = torch.randint(256, (2, n, 64, 64, c), generator=g, dtype=torch.uint8)
        obs[k] = Signal(x, uniform(n) > -0.75, torch.arange(1 - n, 1) * ((4 * t) // n))
    for k, c in (("state", 7), ("touch", 6), ("action", 4)):
        n = t * 4
        obs[k] = Signal(uniform(n, c), uniform(n) > -0.8, channels=uniform(n, c) > -0.9)
    obs["text"] = Signal(torch.randint(1, 120, (2, 2, 48), generator=g))
    return obs, uniform(8, 4), uniform(len(REQUESTS), 16)


def tensors(batch):
    obs, plan, target = batch
    yield plan
    yield target
    for signal in obs.values():
        for v in (signal.values, signal.present, signal.times, signal.channels):
            if v is not None:
                yield v


def identity(batch):
    h = hashlib.sha256()
    for x in tensors(batch):
        h.update(str((x.dtype, tuple(x.shape))).encode())
        h.update(x.contiguous().numpy())
    return h.hexdigest()


def handle(x):
    return str(x.device), x.untyped_storage().data_ptr()


class Saved:
    """Count each distinct storage saved for backward once, excluding persistent data."""

    def __init__(self, model, batch):
        self.excluded = {
            handle(t) for t in (*model.parameters(), *model.buffers(), *tensors(batch))
        }
        self.bytes = {}

    def pack(self, x):
        key = handle(x)
        if key not in self.excluded:
            self.bytes[key] = x.untyped_storage().nbytes()
        return x.detach()

    def measure(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, lambda x: x)


def move(batch, device):
    obs, plan, target = batch
    copied = {
        k: Signal(
            *(
                v.to(device) if v is not None else None
                for v in (s.values, s.present, s.times, s.channels)
            )
        )
        for k, s in obs.items()
    }
    return copied, plan.to(device), target.to(device)


def run_once(m, x, method, *, track=True):
    params = list(m.parameters())
    device = params[0].device
    opt = torch.optim.AdamW(
        params,
        lr=0.0002,
        betas=(0.9, 0.97),
        eps=1e-8,
        weight_decay=0.04,
        foreach=False,
        fused=False,
    )
    before = [p.detach().cpu().clone() for p in params]
    saved = Saved(m, x)
    gc.collect()
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    obs, plan, target = x
    with saved.measure() if track else nullcontext():
        memory = m.observe(obs) if method == "full" else chunked.observe_chunked(m, obs, BLOCKS)
        forecast = m.predict(memory, REQUESTS, plan)
        # Fixed scalar probes exercise both output paths and all forecast types.
        weights = torch.linspace(-1.0, 1.0, m.config.latent, device=device)
        loss = (
            F.smooth_l1_loss(forecast.values, target, beta=0.25)
            + (forecast.latent * weights).sum(-1).mean()
        )
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
    used = [i for i, p in enumerate(params) if p.grad is not None]
    grad = torch.cat([params[i].grad.detach().cpu().flatten() for i in used])
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    step = torch.cat(
        [(p.detach().cpu() - v).flatten() for p, v in zip(params, before, strict=True)]
    )
    prediction = torch.cat([x.flatten() for x in forecast]).detach().cpu()
    record = dict(
        loss=float(loss.detach()),
        norm=float(norm),
        active=grad.numel(),
        saved=sum(saved.bytes.values()),
        peak=peak,
        update=float(step.norm()),
    )
    return record, used, prediction, grad, step


def diff(a, b):
    x, y = a.double(), b.double()
    ensure(torch.isfinite(x).all() and torch.isfinite(y).all(), "Nonfinite measurement")
    delta = x - y
    return dict(
        maximum=float(delta.abs().max()),
        relative=float(delta.norm() / x.norm().clamp_min(1e-12)),
        cosine=float(F.cosine_similarity(x, y, dim=0)),
    )


def trial(name, device, t):
    sha = freeze.lookup(name)["model"]
    batch = fixture(t)
    inputs = move(batch, device)
    out = dict(
        length=t,
        fixture=identity(batch),
        input_bytes=sum(v.numel() * v.element_size() for v in tensors(batch)),
    )
    values = []
    for method in ("full", "blocks"):

        def one(track):
            m = load_checkpoint(
                audit.MODELS / (name + ".pt"), device=device, sha256=sha
            ).model.train()
            return run_once(m, inputs, method, track=track)

        record, used, *measure = one(True)
        if device.type == "cuda":
            # Measure allocator peak again without intercepting saved tensors.
            separate, mask, *control = one(False)
            ensure(used == mask, "Check changed gradients")
            for a, b in zip(measure, control, strict=True):
                ensure(diff(a, b)["relative"] < 1e-3, "Measurement perturbed output")
            record["peak"] = separate["peak"]
        out[method] = record
        values.append((used, measure))
    ensure(values[0][0] == values[1][0], "Unequal parameters in backward")
    for label, a, b in zip(
        ("prediction", "gradient", "step"), values[0][1], values[1][1], strict=True
    ):
        out[label] = diff(a, b)
    return out


def check(d):
    ensure(
        d["sha256"] == freeze.lookup(protocol.PRIMARY)["model"]
        and d["implementation"] == digest(Path(chunked.__file__))
        and d["experiment"] == digest(Path(__file__))
        and d["blocks"] == BLOCKS,
        "Trial provenance",
    )
    for t, x in zip(LENGTHS, d["measurements"], strict=True):
        ensure(t == x["length"] and x["fixture"] == identity(fixture(t)), "Changed fixture")
        ensure(
            x["full"]["active"] == x["blocks"]["active"] > 0
            and 0 < x["blocks"]["saved"] < x["full"]["saved"],
            "Activation accounting",
        )
        for k in ("full", "blocks"):
            ensure(
                x[k]["peak"] is None if d["device"] == "cpu" else x[k]["peak"] > 0, "GPU storage"
            )
        ensure(
            x["prediction"]["maximum"] < 1e-4
            and x["gradient"]["relative"] < 1e-3
            and x["step"]["cosine"] > 0.999,
            "Numerical check exceeded tolerance",
        )


def run(a):
    path = a.out / (a.host + ".json")
    if a.verify:
        report = audit.record(path)
        check(report)
        print("Verified", path)
        return
    device = torch.device("cpu" if a.host == "cpu" else "cuda")
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = dict(
        sha256=freeze.lookup(protocol.PRIMARY)["model"],
        device=str(device) if device.type == "cpu" else torch.cuda.get_device_name(device),
        torch=str(torch.__version__),
        blocks=BLOCKS,
        implementation=digest(Path(chunked.__file__)),
        experiment=digest(Path(__file__)),
        measurements=[],
    )
    for t in LENGTHS:
        x = trial(protocol.PRIMARY, device, t)
        result["measurements"].append(x)
        print(
            t,
            x["full"]["saved"],
            x["blocks"]["saved"],
            x["prediction"]["maximum"],
            x["gradient"]["relative"],
            x["step"]["cosine"],
            x["full"]["peak"],
            x["blocks"]["peak"],
            flush=True,
        )
    check(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=("cpu", "rtx", "a100"), default="cpu")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT)
    run(p.parse_args())
